---
title: Welcome Guide
description: An introduction to using `fast-agent`
social:
  title: Install fast-agent
  tagline: Set up fast-agent, configure secrets, and verify your first run.
  description: Set up fast-agent, configure secrets, and verify your first run.
  alt: fast-agent social card — Install fast-agent
---

Getting started with **`fast-agent`** requires Python 3.12 or newer and
[`uv`](https://docs.astral.sh/uv/).

Install the CLI:

```bash
uv tool install fast-agent-mcp -U
```

If you have multiple Python versions installed, pin the supported Python version:

```bash
uv tool install fast-agent-mcp -U --python 3.12
```

For optional [OpenTelemetry tracing](../ref/open_telemetry.md#install-the-tracing-extra), install `fast-agent-mcp[otel]` instead.

Verify the install:

```bash
fast-agent check
```

Then start the interactive prompt:

```bash
fast-agent go
```

## Updating fast-agent

To upgrade the uv-installed CLI later, run:

```bash
fast-agent update
```

This runs `uv tool install -U fast-agent-mcp`. If you installed fast-agent
with another package manager, use that manager to upgrade it instead.

After an upgrade, Live may display a one-time link to the GitHub repository
beside the version on your third interactive start. The counter is local to
your fast-agent home. The link doesn't check your GitHub account or star
anything. Use `fast-agent --no-update-check go` to skip startup checks and
the link.
