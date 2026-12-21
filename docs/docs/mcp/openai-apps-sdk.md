---
title: OpenAI Apps SDK
social:
  title: OpenAI Apps SDK
  tagline: Discover and validate OpenAI Apps SDK tools and resources.
  description: Discover and validate OpenAI Apps SDK tools and resources exposed by MCP servers.
  alt: fast-agent social card — OpenAI Apps SDK
---

## Overview

**`fast-agent`** automatically detects
[OpenAI Apps SDK](https://developers.openai.com/apps-sdk) integrations exposed
by MCP servers. Detection runs during tool and resource discovery.

OpenAI Apps SDK tools publish:

```text
_meta["openai/outputTemplate"]
```

The value identifies a corresponding `ui://…` resource. The Apps SDK retains
the historical wire MIME type `text/html+skybridge`; fast-agent preserves that
literal for compatibility but uses **OpenAI Apps SDK** in its Python APIs,
diagnostics, and documentation.

## What `fast-agent` checks

- **Template metadata** – verifies that tool `_meta["openai/outputTemplate"]` values are valid URIs. Invalid entries raise warnings so they are easy to spot.
- **Resource availability** – ensures the referenced `ui://` resource exists. Missing resources generate warnings and keep the tool flagged as invalid.
- **MIME-type validation** – confirms the resource exposes `text/html+skybridge`. Non-matching MIME types surface warnings and prevent the tool from being enabled.
- **Unpaired resources** – highlights confirmed Apps SDK resources that no tool references, so server authors can wire them up.

Warnings are captured in `AppServerConfig.warnings`.

## Console Summary

After discovery, open `/mcp` in Live and select a server. The connection tab shows UI capabilities and any validation warnings; the resources tab shows each resource URI and MIME type. Press `?` on a resource for details.

![Live MCP inspector showing the pizza map resource, its ui URI, and text/html+skybridge MIME type](./pics/openai_apps_sdk_summary.png)

## Tool Call Display

The full console renderer identifies the linked `ui://` resource above the tool's structured JSON. The OpenAI client uses that resource for the HTML view. The example below shows the discovery summary and a real tool result from the local pizza-map fixture, rendered with the full console renderer rather than the default Live transcript.

![Full console renderer showing an OpenAI Apps SDK tool and its linked pizza-map resource above the structured response](./pics/openai_apps_sdk_tool.png)

## Programmatic access

Developers can inspect discovered configurations at runtime:

```python
configs = await agent.aggregator.get_app_integration_configs()
hf_config = await agent.aggregator.get_app_integration_config("huggingface")
```

Each `AppServerConfig` contains resources, tools, and warnings. OpenAI Apps SDK
entries have `kind == AppIntegrationKind.OPENAI_APPS_SDK`.

## Feature Gating / Client Spoofing

Some MCP servers gate Apps SDK resources based on the connecting client’s
implementation string. Configure a custom `implementation.name` and
`implementation.version` as described in
[Implementation Spoofing](client-servers.md#implementation-spoofing).

Fast-agent validates and describes Apps SDK resources; it does not host the
OpenAI iframe runtime in the terminal.
