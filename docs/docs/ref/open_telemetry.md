---
title: OpenTelemetry Support for fast-agent
description: Reference for setting up OpenTelemetry with fast-agent, providing observability
  to MCP tool calls and LLM interactions.
social:
  title: OpenTelemetry
  tagline: Trace MCP tool calls and model interactions with OpenTelemetry.
  description: Trace MCP tool calls and model interactions with OpenTelemetry.
  alt: fast-agent social card — OpenTelemetry
---


## Getting Started

OpenTelemetry traces show how fast-agent calls models and MCP tools. Tracing is off by default.

### Install the tracing extra

If you installed the CLI with `uv tool`, install or upgrade it with the `otel` extra:

```bash
uv tool install -U 'fast-agent-mcp[otel]'
```

For a Python project, use `uv add 'fast-agent-mcp[otel]'` or
`pip install 'fast-agent-mcp[otel]'` in the environment that runs your agent.
From a fast-agent source checkout, use `uv run --extra otel fast-agent ...`.

The base install includes the OpenTelemetry API, but not the tracing SDK,
OTLP exporter or provider instrumentation. If `otel.enabled` is already `true`
when you upgrade, install the extra or set `otel.enabled` to `false` before
starting fast-agent. Installing the extra alone does not turn on tracing.

![OpenTelemetry example](./pics/otel_router.png)

## Set up an OpenTelemetry server

For this example, we will use [Jaeger](https://www.jaegertracing.io/) running locally with `docker-compose.yaml`. Create the following `docker-compose` file in a convenient directory:

```yaml title="docker-compose.yaml"
services:
  jaeger:
    image: jaegertracing/jaeger:latest
    container_name: jaeger
    ports:
      - "16686:16686" # Web UI
      - "4318:4318" # OTLP HTTP

    restart: unless-stopped
```

Run `docker-compose up` to download and start the server. Navigate to `http://localhost:16686` to access the Jaeger UI.

## Configure fast-agent

Next, update your `fast-agent.yaml` to enable telemetry:

```yaml title="fast-agent.yaml"
otel:
  enabled: true
  otlp_endpoint: "http://localhost:4318/v1/traces"  # This is the default value
```

Then, run your agent as normal - telemetry is transmitted by default to `http://localhost:4318/v1/traces`. From the Jaeger UI use the "Services" drop down to select **fast-agent** and click "Find Traces" to view the output.

!!! note "OpenAI instrumentation"
    OpenAI SDK spans include prompt and completion content by default.
    Set `TRACELOOP_TRACE_CONTENT=false` to turn off content capture in the
    OpenAI instrumentor.

    Responses API calls using fast-agent's WebSocket transport produce
    agent and root spans, but not the detailed
    `openai.response` provider span. To capture provider metadata such as model and
    response IDs, token usage, and finish reasons, use the SDK-backed SSE transport by
    adding `transport=sse` to the model string, for example
    `responses.gpt-5.6-terra?transport=sse`.

!!! note "Google Gemini instrumentation"
    The Google GenAI SDK instrumentor captures metadata such as the model and
    token usage for both streaming and non-streaming requests. Message content
    is off by default. Set `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY`
    only if your collector may receive prompts, responses, system instructions
    and tool definitions.

!!! note "Anthropic instrumentation"
    Anthropic (including Vertex) spans are emitted natively by the `anthropic` SDK
    using fast-agent's tracer provider. By default they record metadata only (model,
    token usage, finish reasons); set
    `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content` to also capture prompt and
    completion content. See the `ANTHROPIC_OPEN_TELEMETRY*` environment variables in the
    Anthropic SDK documentation for further options.

For full configuration settings, check the [configuration file reference](config_file.md#opentelemetry-settings)
