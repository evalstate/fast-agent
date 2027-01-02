---
title: Command Line Options
description: Command line option reference for fast-agent MCP applications
social:
  title: Command Line Options
  tagline: Reference every fast-agent command-line switch and runtime option.
  description: Reference every fast-agent command-line switch and runtime option.
  alt: fast-agent social card — Command Line Options
---


# Command Line Options

**fast-agent** offers flexible command line options for both running agent applications and using built-in CLI utilities.

## Agent Applications

When running a **fast-agent** application (typically `uv run agent.py`), you have access to the following command line options:

| Option | Description | Example |
|--------|-------------|---------|
| `--model MODEL` | Override the default model for the agent | `--model "$MODEL"` |
| `--agent AGENT` | Specify which agent to use (default: "default") | `--agent researcher` |
| `-m, --message MESSAGE` | Send a single message to the agent and exit | `--message "Hello world"` |
| `-p, --prompt-file <path-or-uri>` | Load and apply a prompt file from a path, HTTP(S) URL, `file://` URI, or `hf://` URI | `--prompt-file conversation.txt` |
| `--quiet` | Disable progress display, tool and message logging | `--quiet` |
| `--version` | Show version and exit | `--version` |
| `--transport {http,stdio,acp,a2a}` | Transport protocol; enabling it also turns on server mode | `--transport http` |
| `--port PORT` | Port for HTTP server (default: 8000) | `--port 8080` |
| `--host HOST` | Host for HTTP/A2A server (default: 127.0.0.1; use 0.0.0.0 only to accept remote clients) | `--host 127.0.0.1` |
| `--instance-scope {shared,connection,request}` | Control server-side agent instancing (default: shared) | `--instance-scope connection` |
| `--workspace DIR` | Override the workspace root; default home becomes `DIR/.fast-agent` | `--workspace ./client-project` |
| `--home DIR` | Override the base fast-agent home | `--home ./agent-home` |
| `--skills DIR` | Override the default skills directory | `--skills ./skills` |
| `--dump DIR` | Export loaded agents as Markdown AgentCards | `--dump ./agent-cards` |
| `--dump-yaml DIR` | Export loaded agents as YAML AgentCards | `--dump-yaml ./agent-cards` |

`--transport` implies server mode when running a Python module directly. Without
`--transport`, the module runs in interactive/message mode. One-shot script runs
with `-m` or `-p` can use Live scrollback on a capable terminal; a script's
redirected output is unchanged. For the packaged CLI's output rules, see
[`fast-agent go`](go_command.md#terminal-display).

### Examples

```bash
# Run interactively with the model string in the MODEL shell variable
uv run agent.py --model "$MODEL"

# Run specific agent
uv run agent.py --agent researcher

# Run with specific agent and model
uv run agent.py --agent researcher --model "$MODEL"

# Send a message to an agent and exit
uv run agent.py --agent summarizer --message "Summarize this document"

# Apply a prompt file
uv run agent.py --prompt-file my_conversation.txt

# Apply a prompt file from Hugging Face Hub generic storage
uv run agent.py --prompt-file hf://buckets/evalstate/home/demo.md

# Run as an HTTP server on port 8080
uv run agent.py --transport http --port 8080

# Run as a stdio server
uv run agent.py --transport stdio

# Get minimal output (for scripting)
uv run agent.py --quiet --message "Generate a report"
```

### Programmatic Control of Command Line Parsing

When embedding FastAgent in other applications (like web frameworks or GUI applications), you can disable command line parsing by setting `parse_cli_args=False` in the constructor:

```python
# Create FastAgent without parsing command line arguments
fast = FastAgent("Embedded Agent", parse_cli_args=False)
```

This is particularly useful when:
- Integrating with frameworks like FastAPI/Uvicorn that have their own argument parsing
- Building GUI applications where command line arguments aren't relevant
- Creating applications with custom argument parsing requirements

To start in scrollback from Python on a POSIX terminal, call
`await agent.interactive(live_mode="scrollback")` on the agent app.

## fast-agent go Command

The `fast-agent go` command runs interactive agents and one-shot prompts
without creating a Python file. [Omit `go` when passing run options](go_command.md#usage),
for example `fast-agent -m "Hello"`. With no arguments, `fast-agent` shows the
command overview. On a capable interactive terminal `go` defaults
to Live fullscreen. On POSIX, use `--live-mode scrollback` for native terminal history.
See the [`go` terminal display options](go_command.md#terminal-display).

For ephemeral runs with no implicit home side effects, use `--no-home`.

To [connect directly to a model endpoint](go_command.md#connecting-directly-to-a-model-endpoint-model-url):

```bash
# Auto-configure a vLLM, llama.cpp, or OpenAI-compatible endpoint by URL
fast-agent --model-url http://localhost:8000

# Opt in to Responses on a server that supports it (default: Chat Completions)
fast-agent --model-url http://localhost:8000 --model-api responses --model '?reasoning=high'

# Read the endpoint token from an environment variable
fast-agent --model-url "https://<endpoint>.endpoints.huggingface.cloud" --model-api-key-env HF_TOKEN
```

Select a configured execution environment with `--environment` / `-E`:

```bash
fast-agent go --environment ubuntu -x
```

For machine-readable one-shot JSON output, use:

```bash
fast-agent go --no-home --message "..." --json-schema ./schema.json
```

This validates the response locally and writes only JSON to stdout.

For one-shot `fast-agent go` runs, attach local files or HTTP(S) URLs with
repeatable `--attach` / `-a` options:

```bash
fast-agent go --message "Summarize this" --attach ./report.pdf
fast-agent go --prompt-file review.md --attach ./evidence.pdf --attach https://example.com/chart.png
```

`--attach` requires `--message` or `--prompt-file`; with `--prompt-file`,
attachments are added to the last user message in the prompt.

For card-based loading and the distinction between `--agent-cards` and `--card-tool`, see [AgentCards and ToolCards](../agents/defining/agent_cards/).

## fast-agent export Command

Use `fast-agent export` to list saved sessions or export one as a Codex-style
JSONL trace or an [ATIF v1.8 trajectory](../guides/agent-traces.md#export-atif-v18).

```bash
# List recent sessions
fast-agent export --list

# Export locally
fast-agent export latest --output trace.jsonl

# Upload to a Hugging Face URL
fast-agent export latest --hf-url hf://buckets/your-name/fast-agent-traces/
```

See the full reference [here](export_command/).

## fast-agent session Command

Remove empty session placeholders left by interrupted startups:

```bash
fast-agent session prune --empty
```

This preserves sessions with history, titles, previews, or pins and skips
sessions currently owned by another fast-agent process.

Set `SESSION_ID` to the source session ID to fork its latest committed checkpoint
without stopping the active owner. Omit `--title` if you don't need a custom title.

```bash
fast-agent session fork "$SESSION_ID" --title "Branch title"
```

Resuming an active session fails with owner details rather than opening a
second writer. Wait for the owner to exit or fork its latest committed
checkpoint. Do not delete files under `sessions-v9/.locks/`; lock-file presence
alone does not mean a session is active.

## fast-agent check Command

Use `fast-agent check` to diagnose your configuration:

```bash
# Show configuration summary
fast-agent check

# Display configuration file
fast-agent check show

# Display secrets file
fast-agent check show --secrets
```

## fast-agent model Command

To choose a model for one chat, run
[`fast-agent go --model`](../models/index.md#selecting-a-model).
The `model` commands manage saved names and model definitions.

| Command | Result |
| --- | --- |
| [`fast-agent model setup`](../models/index.md#set-a-model-reference) | Pick a reference, then assign a model. Use `--dry-run` for a preview. |
| `fast-agent model doctor` | Inspect readiness and unresolved references. |
| [`fast-agent model export --dry-run`](../models/model_overlays.md#export-a-catalog-entry) | Search the built-in catalog and preview an overlay. Omit `--dry-run` to save. |
| [`fast-agent model llamacpp`](../models/providers/llamacpp.md#persisted-and-remote-overlays) | Choose a server model and save its connection as an overlay. |
| `fast-agent model llamacpp list` | Show discovered models. Use `--url http://localhost:9931` to select a server. |

Use [`fast-agent local --model`](../models/providers/llamacpp.md#everyday-usage)
to pick a llama.cpp model just for this run. In scripts, pass a name directly
or use `fast-agent model llamacpp list --json` for discovery.

## fast-agent scaffold Command

Create a new agent project with configuration files:

```bash
# Set up in current directory
fast-agent scaffold

# Set up in a specific directory
fast-agent scaffold --config-dir ./my-agent

# Force overwrite existing files
fast-agent scaffold --force
```

## fast-agent quickstart Command

Create example applications to get started quickly:

```bash
# Show available examples
fast-agent quickstart

# Create workflow examples
fast-agent quickstart workflow .

# Create researcher example
fast-agent quickstart researcher .

# Create data analysis example
fast-agent quickstart data-analysis .

```
