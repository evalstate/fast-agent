---
title: Google
social:
  title: Google
  tagline: Configure Gemini models with the native Google provider.
  description: Configure Gemini models with the native Google provider.
  alt: fast-agent social card — Google
---

# Google

Google is natively supported in `fast-agent` using the Google GenAI libraries.

Google models have support for attaching YouTube URLs for video and transcript understanding.
Gemini models that support Grounding with Google Search can also use provider-side web search via
the standard `web_search` model-string option.

## Gemini Developer API

**YAML Configuration:**

```yaml
google:
  api_key: "your_google_key"
```

**Environment Variables:**

- `GOOGLE_API_KEY`: Your Google API key

Both `gemini` and `helium` select Gemini Helium (`google.gemini-helium`).
Helium replaces Hydrogen in the picker. Use `hydrogen` to select Hydrogen explicitly,
or `gemini38`, `gemini38flash`, or `gemini3.8flash` for Gemini 3.8 Flash.

Gemini 3.8 Flash capabilities were verified against the official [Gemini model page](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash),
[Vertex model page](https://cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-8-flash),
[migration guide](https://ai.google.dev/gemini-api/docs/latest-model), and
[pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.8-flash) on September 5, 2026.

## Google Cloud Vertex AI

On Vertex, `google-vertex.gemini` defaults to [Gemini 4 Neon](https://docs.cloud.google.com/gemini/platform/models/gemini/4-neon).
Use `google-vertex.neon` to select Neon explicitly. Neon and
[Helium](https://docs.cloud.google.com/gemini/platform/models/gemini/helium)
require verified enterprise access on Vertex. If your project doesn't have that
access, choose the publicly available
[`google-vertex.hydrogen`](https://docs.cloud.google.com/gemini/platform/models/gemini/4-hydrogen)
explicitly; fast-agent doesn't switch models for you.

Bare `gemini` still selects Helium on the Developer API. You can configure both
routes without switching one to the other; leave the legacy
`google.vertex_ai.enabled` setting unset. An existing `enabled: true` still
redirects `google.*` to Vertex.

### Set up Vertex

In the project you want to use, enable billing and the Vertex AI API, and grant
your calling identity permission to use Vertex AI (typically the **Vertex AI User**
role, `roles/aiplatform.user`). See [Google Cloud authentication and setup](https://docs.cloud.google.com/gemini/platform/models/start/gcp-auth).

Vertex uses **Application Default Credentials (ADC)**, not `GOOGLE_API_KEY` or
the credentials from `gcloud auth login`. If you already have ADC (for example,
an attached service account on Google Cloud or a credential configuration set
with `GOOGLE_APPLICATION_CREDENTIALS`), you don't need `gcloud`. For local
interactive setup with the [Google Cloud CLI](https://docs.cloud.google.com/sdk/docs/install), run:

```bash
fast-agent auth provider login google-vertex
```

With no existing ADC, this runs `gcloud auth application-default login` in an
interactive terminal. If the CLI isn't installed, install it for interactive
login or configure ADC separately. You don't need the CLI to use the Developer
API.

Set the request project and check your setup:

```bash
export GOOGLE_CLOUD_PROJECT=my-cloud-project
fast-agent auth provider show google-vertex
fast-agent model doctor --provider google-vertex
```

Alternatively, set the project (and optionally the location) in `fastagent.config.yaml`:

```yaml
google:
  vertex_ai:
    project_id: "my-cloud-project"
    location: global
```

The project is resolved from `google.vertex_ai.project_id`, then
`GOOGLE_CLOUD_PROJECT`, then `GCLOUD_PROJECT`, then a project supplied by ADC
when available. fast-agent doesn't run `gcloud` to look up a project or use the
ADC quota project as the request project. Set the project explicitly to avoid
depending on ADC's project discovery.
The location is resolved from `google.vertex_ai.location`, then
`GOOGLE_CLOUD_LOCATION`, then `global`. Explicit `google-vertex.*` models read
`base_url`, `default_headers` and `service_tier` from `google.vertex_ai`.

### Check access and troubleshoot

The status commands check setup, not whether Google will accept an inference
request. For missing ADC, check which credentials are available to your process.
For a missing project, set it explicitly as shown above. If inference is denied
or the model isn't found, check the API, billing, IAM permissions, and whether
the model is available to your project in the selected location.

Start with Standard (omit `service_tier`). Google may apply implicit caching on
eligible requests; cache hits and savings aren't guaranteed. Use `/usage` to
see reported cache reads. To test inference, send a small prompt (this can incur charges):

```bash
fast-agent go --model google-vertex.neon --message "Say hello."
```

## Gemini Helium and Gemini 4 (native API)

| Native model | Short alias | Thinking levels | Default thinking |
| --- | --- | --- | --- |
| [`google.gemini-helium`](https://aistudio.google.com/docs/models/gemini-helium) | `helium` | minimal, low, medium, high, xhigh | high |
| [`google.gemini-4-neon`](https://aistudio.google.com/docs/models/gemini-4-neon) | `neon` | low, medium, high, xhigh | high |
| [`google.gemini-4-argon`](https://aistudio.google.com/docs/models/gemini-4-argon) | `argon` | low, medium, high | medium |
| [`google.gemini-4-hydrogen`](https://aistudio.google.com/docs/models/gemini-4-hydrogen) | `hydrogen` | low, medium, high, xhigh | high |
| [`google.gemini-4-carbon`](https://aistudio.google.com/docs/models/gemini-4-carbon) | `carbon` | low, medium, high | medium |

```bash
fast-agent go --model 'helium?reasoning=minimal'
fast-agent go --model 'neon?reasoning=xhigh'
fast-agent go --model 'argon?reasoning=low'
fast-agent go --model 'google.gemini-4-hydrogen?reasoning=xhigh'
fast-agent go --model 'carbon?web_search=on'
```

Helium succeeds Hydrogen. Its API ID is `gemini-helium` (without `4`).
`gemini-4-helium` and `google.gemini-4-helium` also resolve to the new ID.

All five accept text, images, audio, video and PDFs, return text, and support function calling,
JSON Schema output and Google Search grounding. All five support Flex on the Developer API only. They share a **1,048,576-token window
for input and output combined**. fast-agent uses a 65,536-token output limit by default;
a single non-streaming hop on Argon or Carbon is limited to 32,768. The separate
[long decode](https://aistudio.google.com/docs/long-decode?generate-content=true) capability
does not make 1M the default output budget. Neon is paid-tier only (no Free tier). Use a named [thinking level](https://aistudio.google.com/docs/thinking)
rather than sampling controls or a numeric thinking budget.

The native provider uses `generateContent` / `streamGenerateContent`, not a chat-completions
proxy or a server-stored Interactions session. fast-agent uses the Google GenAI SDK's
default Gemini Developer API version (`v1` in SDK 3.x). For preview models or features
that require the beta endpoint, set `GOOGLE_GENAI_API_VERSION=v1beta`.
Copilot routes have [separate credentials and capabilities](copilot.md).

**Tracing:** The current OpenTelemetry Google instrumentor requires `google-genai <3`;
it skips SDK-level Google spans with SDK 3.4. fast-agent's agent and MCP spans do not
depend on that instrumentor.

## Resuming tool calls

Native Google sessions and JSON history saves keep Gemini's opaque
[thought signatures](https://aistudio.google.com/docs/thought-signatures?generate-content=true)
with the original model parts. This lets Gemini accept a pending tool result after a reload
or model switch, even before the next user prompt. Treat saved JSON as sensitive.
ATIF traces are for diagnostics, not a substitute for resumable history.

If an older transcript lacks signatures, or you edited the signed message, start a
new user turn rather than continuing with just the tool result. Check whether the tool
already ran before retrying it.

## Reasoning, search, and multimodal input

Google models support model-dependent thinking controls, structured outputs, multimodal inputs, and
Grounding with Google Search.

```bash
fast-agent --model gemini
fast-agent --model "gemini38flash?reasoning=medium"
fast-agent --model "gemini3?reasoning=auto"
fast-agent --model "google.gemini-3.1-pro-preview?reasoning=high"
fast-agent --model "gemini3?web_search=on"
fast-agent --model "google.gemini-3.8-flash?web_search=on"
fast-agent --model "gemini38flash?service_tier=flex"
```

Useful query parameters:

- `reasoning=auto|minimal|low|medium|high|xhigh|off` where the selected Gemini model advertises thinking
  controls
- `web_search=on|off` for Grounding with Google Search on supported Gemini models
- `structured=json` for JSON schema structured outputs
- sampling controls such as `temperature`, `top_p`, and `top_k` where applicable

Gemini 3.8 Flash is a GA coding and agent model with a 1M-token context window, 64K maximum
output, and `low`, `medium`, or `high` thinking levels (`medium` by default). It does not accept
sampling parameters, numeric thinking budgets, or `candidate_count`; fast-agent omits those fields
from native requests. Introductory pricing through December 31, 2026 is $0.75 per million input
tokens and $3.75 per million output tokens.

## Flex inference

Gemini 3.8 Flash supports Google's synchronous, best-effort Flex tier:

```bash
fast-agent --model "gemini38flash?service_tier=flex"
```

Or configure Flex as the Google default:

```yaml
google:
  api_key: "your_google_key"
  service_tier: flex
```

In the interactive prompt, press **Shift+Tab** to cycle between Standard and Flex. The existing
`/fast flex` command is a shortcut for `/model fast flex`; `/fast off` returns to Standard.
The command name predates Gemini support, so Flex remains available even though it is intentionally
slower than the default tier.

Flex targets latency-tolerant work and may take 1–15 minutes. Fast-agent uses a 900-second
stream/request timeout by default while Flex is selected; an explicit `streaming_timeout` query
still takes precedence. Capacity errors such as HTTP 503 remain retryable.

Developer API requests use Google's native `serviceTier: flex` field. Vertex Flex requires the
`global` location and uses the documented Vertex shared/Flex routing headers with API version `v1`.
fast-agent supports [Vertex Flex](https://docs.cloud.google.com/gemini/platform/models/consumption-options/paygo/flex)
on selected Gemini 3.x models, for example `google-vertex.gemini38flash?service_tier=flex`.
Vertex Flex is not available for Gemini 4 or Helium.

| Period | Input | Output including thinking | Cached input | Cache storage |
| --- | ---: | ---: | ---: | ---: |
| Through Dec 31, 2026 | $0.375/M | $1.875/M | $0.0375/M | $0.50/M tokens/hour |
| From Jan 1, 2027 | $0.75/M | $3.75/M | $0.075/M | $1.00/M tokens/hour |

When `web_search=on`, fast-agent sends Google's native `GoogleSearch` tool and formats grounding
metadata as citations in the text response when Google returns citation spans. Search can be toggled
from the `/model web_search` command or the interactive model controls on models that advertise
support.

Current fast-agent metadata marks Google Search as supported on Gemini 2.0 Flash, Gemini 2.5, and
Gemini 3.x aliases, including Gemini 3.8 Flash. Check
[Models Reference](../models_reference/) for the generated capability view.

**Model Name Aliases:**

--8<-- "_generated/model_aliases_google.md"

