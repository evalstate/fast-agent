---
title: fast-agent go command
description: Describes how to use the fast-agent go command to quickly connect to
  and test MCP Servers, including STDIO, SSE and Streaming support.
social:
  title: fast-agent go
  tagline: Quickly connect to MCP servers over STDIO, SSE, and streaming transports.
  description: Quickly connect to MCP servers over STDIO, SSE, and streaming transports.
  alt: fast-agent social card — fast-agent go
---


## `fast-agent go` command

The `go` command runs an interactive agent or a one-shot prompt without creating
an `agent.py` file.

### Usage

```bash
fast-agent go                       # Start an interactive session
fast-agent go -m "Explain this"     # Send one message and exit
fast-agent -m "Explain this"        # Same command, with go omitted
```

**You can omit `go` when you pass a run option.** For example, `fast-agent -x`
and `fast-agent go -x` start the same session. `--home`, `--workspace`, or
`--agent-profile` with a value also start a session if you don't name a command.
`fast-agent` on its own shows the command overview and exits. Use `-m` or
`--message` for a prompt, not a positional argument.

Put root-only options such as `--no-update-check` **before** the command or
the first run option. An explicit command keeps its own arguments:

```bash
fast-agent --no-update-check -q --timeout 30 -m "Summarize the plan"
fast-agent --home ./demo check      # Check configuration, not a chat
fast-agent -m "serve"               # Send the word "serve", not a server command
```

Use `fast-agent --help` (or `-h`) for the command list, `fast-agent go --help`
for run options, and `fast-agent --version` for the installed version.
`fast-agent -v` (`--verbose`) shows full descriptions in the overview;
`--no-color` disables color there. These are not agent logging or Live settings.

### Terminal display

On a capable interactive terminal, Live starts in fullscreen with the **Clean**
View Mode by default. On POSIX, use `--live-mode scrollback` for native terminal
history or press **Ctrl+O** during a chat to switch views. Windows uses fullscreen
for chat. With `--quiet`,
redirected input or output, or `TERM=dumb`, the interactive loop reads one
message per line and prints plain replies. Use `/exit` or EOF to finish.

With `--message` or `--prompt-file`, a capable stdout TTY gets output-only Live
scrollback, even if stdin is redirected. One-shot Live output uses **Compact**
when [`tui.detail`](config_file.md#terminal-display-settings) is **Clean** (the
default), so it still shows the completed-turn receipt. Other View Modes are
used as configured.

If stdout is redirected, `TERM=dumb`, or `--quiet` is set, the final text is
printed once without the Live display or receipt. Structured output still
writes only JSON to stdout. See
[Migrating to Live](../guides/migrating-to-0-11.md) for examples and upgrade instructions.

### Options

- `--name TEXT`: Name for the agent (default: "fast-agent")
- `--instruction`, `-i <path or uri>`: File name, HTTP(S) URL, `file://` URI, or `hf://` URI for [System Prompt](../agents/instructions/)
- `--config-path`, `-c <path or uri>`: Path, HTTP(S) URL, `file://` URI, or `hf://` URI to config file
- `--servers <server1>,<server2>`: Comma-separated list of server names to enable from config
- `--url TEXT`: Comma-separated list of HTTP/SSE URLs to connect to directly
- `--auth TEXT`: Bearer token for authorization with URL-based servers
- `--a2a <url>`: Connect to a [remote A2A agent](../a2a/client.md) by base URL or AgentCard URL (repeatable).
- `--a2a-transport <JSONRPC|HTTP+JSON>`: Prefer a specific transport for `--a2a`.
- `--a2a-oauth` / `--no-a2a-oauth`: Force or disable browser OAuth for `--a2a`.
- `--agent-profile <name>`: Select a [Hugging Face OAuth identity](../models/providers/huggingface.md#choosing-a-hub-identity) for this run, overriding `HF_PROFILE` without switching the saved login. This is independent of `--model-profile`.
- `--mcp-protocol <auto|modern|legacy>`: Select the protocol for startup `--url`, `--npx`, `--uvx`, and `--stdio` targets.
- `--client-metadata-url TEXT`: OAuth Client ID Metadata Document URL for URL-based servers when dynamic client registration is not available
- `--model`, `--models <model_string>`: Select a [model string](../models/index.md#model-string-format) for this run. With `go`, omit the value to open the interactive [model picker](../models/index.md#selecting-a-model). This requires a supported terminal and cannot be combined with `--message`, `--prompt-file`, `--resume`, `--model-url`, or `--model-profile`. On `serve` and `acp`, `--model` requires a value.
- `--model`, `--models <model1>,<model2>,...`: Run one agent per model in parallel and [compare responses side by side](#comparison-mode-multiple-models)
- `--local`: Connect to [llama.cpp](../models/providers/llamacpp.md#everyday-usage). `fast-agent local` is shorthand for `fast-agent go --local`.
- `--base-url <url>`: Override the model endpoint without changing the provider. On resume, use this flag for [sessions started with `--local`](../models/providers/llamacpp.md#resume-a-local-session).
- `--model-url <url>`: [Connect to vLLM, llama.cpp or another OpenAI-compatible model server](#connecting-directly-to-a-model-endpoint-model-url) using a bare origin or `.../v1`
- `--model-api <chat|responses>`: Choose Chat Completions (default) or the experimental Responses API for `--model-url`
- `--model-profile <catalog-model>`: Use a catalog model's capabilities without changing the model name sent to the server
- `--model-auth <token>`: Bearer token for `--model-url` (optional `Bearer ` prefix; kept in memory only and separate from MCP `--auth`). Prefer `--model-api-key-env` (or `HF_TOKEN` / config) to avoid exposing tokens in shell history or process lists
- `--model-api-key-env <ENV_VAR>`: Environment variable name containing the API key for `--model-url` (preferred over `--model-auth` for avoiding argv visibility)
- `--environment`, `-E <name>`: Select a named execution environment from config
- `--pack`, `--card-pack <name>`: Ensure a named card pack is installed in the selected environment before starting
- `--pack-registry <path or uri>`: Marketplace file path, HTTP(S) URL, `file://` URI, or `hf://` URI used to resolve `--pack` when it is not already installed
- `--agent-cards`, `--card <path or uri>`: Load AgentCards as runnable agents from a path, HTTP(S) URL, `file://` URI, or `hf://` URI (repeatable)
- `--card-tool <path or uri>`: Load AgentCards from a path, HTTP(S) URL, `file://` URI, or `hf://` URI and attach them as tools to the selected/default agent (repeatable)
- `--agent <name>`: Target a specific loaded agent by name for `--message`, `--prompt-file`, and initial interactive mode
- `--message`, `-m TEXT`: Message to send to the agent (skips interactive mode)
- `--attach`, `-a <path or url>`: Attach a local file or HTTP(S) URL to a one-shot `--message` or `--prompt-file` run (repeatable). With `--prompt-file`, attachments are added to the last user message.
- `--json-schema <path or uri>`: Path, HTTP(S) URL, `file://` URI, or `hf://` URI to a JSON Schema file used for one-shot structured output
- `--schema-model <module.path:ClassName>`: Pydantic `BaseModel` import path used for one-shot structured output
- `--structured-tool-policy <auto|always|defer|no_tools>`: Control whether tools may be used with one-shot structured output
- `--results <path>`: Write the resulting history to a file, or per-model suffixed files in comparison mode
- `--trajectory-output <path>`: Write a self-contained ATIF v1.8 JSON trajectory for a one-shot run
- `--trajectory-format atif`: Select the direct trajectory format (currently ATIF)
- `--atif2-output`, `--atif2 <path.atif.jsonl>`: Capture a native ATIF v2 event journal and consolidated trajectory without saving a resumable session by default. Both paths must be new. Retained media uses a [sibling `blobs/` directory](../guides/atif.md#record-a-new-run).
- `--atif2-with-session`: With `--atif2`, save a resumable session too. Required to combine `--resume` with ATIF v2 capture. Incompatible with `--no-home` and `--isolated`.
- `--atif2-exclude-tool-errors`: With `--atif2`, omit pre-dispatch rejection messages and returned error output, including nested calls, from the journal and consolidated file. Error status and code remain. By default both files include [these diagnostics](../guides/atif.md#diagnose-a-failed-tool), which can contain sensitive data. This does not change what the model receives or redact a separate v1.8 export.

For Harbor-style one-shot execution, keep the Fast-Agent result artifact and
the interoperability trajectory separate:

```bash
fast-agent go \
  --message "$INSTRUCTION" \
  --workspace . \
  --home /logs/agent/fast-agent-home \
  --shell \
  --results /logs/agent/fast-agent-results.json \
  --trajectory-output /logs/agent/trajectory.json
```

The trajectory is one self-contained `ATIF-v1.8` JSON document. Recorded
agent-as-tool invocations are embedded in `subagent_trajectories`; Harbor does
not need to inspect Fast-Agent session files or private message channels.

- `--workspace <path>`: Use an existing directory as the workspace root; when `--home` is omitted, the home defaults to `<workspace>/.fast-agent`
- `--home <path>`: Use `<path>` as the `.fast-agent` home itself (cards load from `<path>/agent-cards/`); relative paths resolve under the selected workspace
- `--no-home`: Run in ephemeral mode (disable implicit home card loading, session persistence/resume, and permission-store side effects)
- `--isolated`: Embedded one-shot mode. Config, secrets, credentials and model references are still read from the home, but nothing is written there (no sessions, no log file, no telemetry), and shell/filesystem tools, subagents, skills, AgentCards, plugins and hooks are disabled regardless of config. Only MCP servers named with `--servers` or passed via `--url`/`--stdio`/`--npx`/`--uvx` are attached. Requires `--message` or `--prompt-file`; combining it with options that would re-enable any of the above (`--shell`, `--card`, `--skills-dir`, `--resume`, `--no-home`, ...) is an error
- `--resume [id|latest]`: Resume the latest session (or use a short label or full ID from `fast-agent session list`) and restore its saved model, web-search/web-fetch state, Delegate/Orchestrate/Harness capability mode, and per-agent shell availability without opening the startup picker. Saved shell access is restored only in the same local workspace; `--no-shell` disables it and `--shell` explicitly enables it. ACP-originated sessions do not inherit shell access. Older sessions without saved shell state require `--shell`. On a miss the CLI can [copy an eligible older session once](../guides/sessions.md#resume-or-import-an-older-session), leaving the original untouched. Use `fast-agent session migrate` to preview all older sessions. A session already active in another process is rejected; use `fast-agent session fork <id>` to branch its latest committed checkpoint.
- `--subagents` / `--no-subagents`: Enable or disable the built-in `subagent` tool for the selected or generated agent
- `--subagent-model <model_string>`: Enable built-in subagents and force every one to use this model
- `--herdr` / `--no-herdr`: Enable or disable [Herdr coordination tools](../guides/herdr.md).
- `--image-gen` / `--no-image-gen`: Enable or disable the built-in `generate_image` and `edit_image` tools. See [image model selection and defaults](config_file.md#image-generation-settings).
- `--image-gen-model <model_string>` (or `--image-gen=<model_string>`): Enable image generation with a specific model or provider shorthand.
- `--prompt-file`, `-p <path or uri>`: Path, HTTP(S) URL, `file://` URI, or `hf://` URI to a prompt file to use (either text or JSON)
- `--skills-dir`, `--skills <path>`: Override the default skills directory
- `--stdio "<command> <options>"`: Run the command to attach a STDIO server (enclose arguments in quotes)
- `--npx "@package/name <options>"`: Run an NPX package as a STDIO server (enclose arguments in quotes)
- `--uvx "@package/name <options>"`: Run an UVX package as a STDIO server (enclose arguments in quotes)
- `--shell`, `-x`: Enable a local shell runtime and expose shell tools (canonical `shell` under PTC) (bash or pwsh)
- `-xx`: Enable both local shell access and built-in subagents
- `--no-shell`: Disable local shell/filesystem tools, even when skills or agent config request them
- `--ptc` / `--no-ptc`: Enable or disable [programmatic tool calling](config_file.md#programmatic-tool-calling-ptc), overriding the model string, YAML configuration and [model default](config_file.md#ptc-model-defaults). On [native Windows](../guides/ptc.md#native-windows-experimental), PTC is experimental. Use `--no-ptc` to disable it.
- `--ptc-search`: Enable PTC and force [tool search](config_file.md#tool-search) for eligible functions even when their stubs total 32 KiB or less. Cannot be combined with `--ptc-all` or `--no-ptc`.
- `--ptc-all`: Enable PTC with all function stubs upfront. Cannot be combined with `--ptc-search` or `--no-ptc`.
- `--reload`: Enable manual AgentCard reloads with `/reload`
- `--watch`: Watch AgentCard paths and reload automatically
- `--live`: Explicitly request Live mode. Requires interactive TTY stdin and stdout and a non-dumb terminal; cannot be combined with `--quiet` or one-shot options.
- `--live-mode <fullscreen|scrollback>`: Choose the starting Live view. This implies `--live` and has the same constraints. [Scrollback](../guides/tui.md#choose-a-terminal-view) needs a POSIX terminal. Windows uses fullscreen.
- `--timeout`, `-t <seconds>`: Maximum one-shot execution duration for `--message` or `--prompt-file` runs
- `--quiet`, `-q`: Use plain replies in chat or print only direct output for a one-shot run. Use `fast-agent go -q` for a quiet session with no other run options. `-q` alone does not start a session.
- `--no-update-check` (root only): Skip startup checks for fast-agent and plugin updates and the recommended plugin offer. This does not disable other network access.

### Examples

Most examples use your default model.
For explicit selection, set `MODEL` to a [model string](../models/index.md#model-string-format)
in your shell. For comparisons, set `OTHER_MODEL` to a second model string.

```bash
# Start an interactive session
fast-agent go

# Override the default model for this run
fast-agent --model "$MODEL"

# Install or reuse a card pack, then launch immediately
fast-agent go --pack analyst

# Resolve a pack from a specific marketplace file
fast-agent go --pack analyst --pack-registry ./marketplace.json

# Multi-agent pack: target one specific agent
fast-agent go --pack analyst --agent planner

# Use shell access and select a model for built-in subagents
fast-agent -xx --subagent-model "$MODEL"

# Enable built-in generate_image and edit_image tools (auto-selects image model)
fast-agent go --image-gen

# Select an image provider independently of the main model
fast-agent go --image-gen=openai

# Specifying servers from configuration
fast-agent go --servers=fetch,filesystem

# Directly connecting to HTTP/SSE servers via URLs
fast-agent go --url=http://localhost:8001/mcp,http://api.example.com/sse

# Connecting to an authenticated API endpoint
fast-agent go --url=https://api.example.com/mcp --auth=YOUR_API_TOKEN

# Run an NPX package directly
fast-agent --npx @modelcontextprotocol/server-everything 

# Non-interactive mode with a single message
fast-agent go --message="What is the weather today?"

# Unattended runs can also select a model through the environment
FAST_AGENT_MODEL="$MODEL" fast-agent go --message="Summarize this report"

# Attach files or URLs to a one-shot message
fast-agent go --message "Summarize these" --attach ./report.pdf --attach https://example.com/chart.png

# Embedded run: home config is read, nothing is written, only the named MCP server is attached
fast-agent go --isolated --servers docs --message "Find the retry policy" --results ./out.json

# Machine-readable structured one-shot output
fast-agent go --no-home --model "$MODEL" --message "What is the weather in London?" --json-schema ./schema.json

# Use a prompt stored in Hugging Face Hub generic storage
fast-agent go --prompt-file hf://buckets/evalstate/home/demo.md

# Target one specific loaded agent when multiple agents are available
fast-agent go --agent-cards ./agents --agent researcher

# Send one message to a specific loaded agent and exit
fast-agent go --agent-cards ./agents --agent qa --message "run smoke checks"

# Using a prompt file
fast-agent go --prompt-file=my-prompt.txt

# Attach evidence to the last user message in a prompt file
fast-agent go --prompt-file=my-prompt.txt --attach ./evidence.pdf

# Specify a system prompt file
fast-agent go -i my_system_prompt.md

# Specify a skills directory (overrides default search paths)
fast-agent go --skills ~/my-skills/

# Provider LLM shell access (use at your own risk)
fast-agent go -x

# Run shell-enabled agents in a configured environment
fast-agent go --environment ubuntu -x

```

### Native ATIF v2 capture

The built-in v2 recorder is opt-in. It works with a
one-shot command or an interactive session, independently of `--live` (the
terminal UI). To compare v1 and v2 on **one** execution:

```bash
fast-agent go --message "$INSTRUCTION" --shell \
  --trajectory-output logs/trajectory.json \
  --atif2 logs/trajectory.atif.jsonl
```

- `trajectory.json` remains the self-contained v1.8 file. Leave that option
  enabled for consumers that expect v1, including the Harbor v1 viewer.
- `trajectory.atif-e.jsonl` is the live journal. Each event is flushed to the
  OS before returning to the caller, not synced to durable storage. On hard
  termination, the last line may be incomplete. A dispatched action without a
  receipt has an **unknown** outcome; never automatically retry it.
- `trajectory.atif.jsonl` is published after validation and consolidation on
  exit, including handled cancellation. Use a local filesystem supporting hard
  links. A recording error fails the requested export, not the tool call.
- Both v2 files include a [direct-capture producer declaration](../guides/atif.md#identify-a-direct-recording).
  Review first-request system instructions, error diagnostics and any
  sibling media blobs before sharing either file.

See [Agent Traces](../guides/agent-traces.md) for format selection and
[ATIF v2](../guides/atif.md) for inspection, recovery and Python capture.

`--atif2` disables session persistence for this invocation even when
`session_history: true`. Add `--atif2-with-session` to force persistence on
instead, even when `session_history: false`. Neither option changes your
configuration file or suppresses `--results` or `--trajectory-output`.

Capture starts with this execution, not the full history of a resumed agent.
Use a new destination on every run. Runtime hooks record new inputs, model
returns and per-tool receipts. The `ai.fast-agent` extensions distinguish
lifecycle notifications, hook edits, synthetic replies and nested programmatic
tool calls from new user turns or model calls. Local fast-agent herdr workers
can [inherit capture](../guides/atif.md#record-local-herdr-workers) and write
separate journals under `<stem>.children/`. Template commands are not rewritten.
Background tasks that started before capture may have only their later inbox
delivery recorded. Token totals with incomplete usage are lower bounds.

**Keep both files and any sibling `blobs/` directory private.** They can contain prompts, reasoning, command
arguments, media and tool output. The recorder excludes internal replay
channels and masks selected credential keys, but it does not sanitize
arbitrary text. The persisted export command's `--privacy-filter` does not
apply here. Do not upload these files without a separate privacy review.

### Machine-readable JSON output

Use `--json-schema` when you need a strict scripting/automation contract from `fast-agent go`.

Rules:

- `--json-schema` must be combined with exactly one of:
  - `--message`
  - `--prompt-file`
- stdout contains only the final validated JSON document
- errors and diagnostics go to stderr
- this mode is not supported with multi-model fan-out

Recommended automation pattern:

- use `--no-home` to avoid implicit home side effects
- keep input one-shot with `--message` or `--prompt-file`
- provide a schema file that describes the exact payload you want

```bash
fast-agent go \
  --no-home \
  --model "$MODEL" \
  --message "What is the weather in London?" \
  --json-schema ./schema.json
```

When you need exact JSON on stdout, prefer this mode over parsing chat output or exported histories.

### Comparison mode (multiple models)

Pass a comma-separated list to `--models` (or `--model`) to run one agent per model in parallel and compare responses side-by-side.

How it works:

- `--instruction` / `-i`, `--servers`, `--url`, and other connection options apply to every model agent.
- Each model string becomes a separate agent name in the output.
- Interactive mode (default): every prompt is sent to all models and results are shown in a comparison view.
- Non-interactive: use `--message` or `--prompt-file` to run once and print results for each model.

```bash
fast-agent go --models "$MODEL,$OTHER_MODEL"

# Route to one model agent directly (instead of side-by-side parallel output)
fast-agent go --models "$MODEL,$OTHER_MODEL" --agent "$MODEL" --message "Summarize this"
```

### Agent targeting notes

- Use `--agent` when you loaded multiple agents (for example with `--agent-cards`).
- If `--instruction` points to a local file, fast-agent may derive an internal default agent name
  from the file name (for example `research.md` -> `research`). `--agent` still takes precedence
  for explicit targeting.
- Explicit targeting can include tool-only agents when needed for testing.

### AgentCards vs ToolCards

`tool-cards` are not a separate file format. They are still AgentCards.

- `--agent-cards`: load cards as normal runnable agents.
- `--card-tool`: load cards, then attach those loaded agents as tools to a parent agent.

By default, `fast-agent go` will auto-discover cards from your home when present:

- `<home>/agent-cards/` for runnable agents
- `<home>/tool-cards/` for cards to attach as tools

When `--no-home` is set, this implicit discovery is disabled. Explicit `--agent-cards` and
`--card-tool` values still work.

Cards loaded via `--agent-cards` / `--card-tool` can include `mcp_connect` entries;
those runtime MCP servers are resolved and attached automatically during startup.

See [AgentCards and ToolCards reference](../agents/defining/agent_cards/) for details and recommended layout.

### Card packs

Use `--pack` when you want fast-agent to install or reuse a named card pack in
the selected home and then launch immediately.

Typical flow:

1. Resolve the home from `--home`, `<path>/.fast-agent` when using `--workspace <path>`, or normal fast-agent settings
2. Reuse the pack if it is already installed there
3. Otherwise resolve it from the configured marketplace (or `--pack-registry`)
4. Install it into the home
5. Continue through the normal `fast-agent go` startup path

Notes:

- `--pack` cannot be combined with `--no-home`
- `--model` is a fallback only; an explicit model declared in an AgentCard still takes precedence
- Some packs install multiple agents, so you may also want `--agent <name>`

### `--no-home` mode

Use `--no-home` when you want to run without implicit home side effects.

- Session persistence is disabled.
- Session resume is disabled.
- Default home card auto-loading is disabled.

Conflicts (fail fast):

- `--no-home` + `--home`
- `--no-home` + `--resume`
- `--no-home` + `--pack`

### URL Connection Details

The `--url` parameter allows you to connect directly to HTTP or SSE servers using URLs.

- URLs must have http or https scheme
- The transport type is determined by the URL path:
  - URLs ending with `/sse` are treated as SSE transport
  - URLs ending with `/mcp` or automatically appended with `/mcp` are treated as HTTP transport
- Server names are generated automatically based on the hostname, port, and path
- The URL-based servers are added to the agent's configuration and enabled

### Authentication

The `--auth` parameter provides authentication for URL-based MCP servers:

- When provided, it creates an `Authorization: Bearer TOKEN` header for all URL-based servers
- This is commonly used with API endpoints that require authentication
- Example: `fast-agent go --url=https://api.example.com/mcp --auth=12345abcde`

### Connecting directly to a model endpoint (`--model-url`)

Use `--model-url` to connect to vLLM, llama.cpp or another OpenAI-compatible
model server without saving a configuration. Supply the server origin or its
`/v1` URL. Use `--url` separately for MCP servers.

```bash
# Use the first loaded model, or the first listed if none is marked loaded
fast-agent go --model-url http://localhost:8000

# Request a reasoning level without changing the discovered model
fast-agent go --model-url http://localhost:8000 --model '?reasoning=high'

# Opt in to Responses on a server that supports it
fast-agent go --model-url http://localhost:8000 --model-api responses

# Authenticate the model endpoint and an MCP server separately
fast-agent go --model-url https://inference.example.com/v1 --model-api-key-env MY_ENDPOINT_KEY \
  --url https://mcp.example.com/mcp --auth "$MCP_TOKEN"
```

Use `--model <served-id>` to select a different model. If the server lists
an alias, `--model-profile <catalog-model>` supplies its capabilities without
changing the ID sent to the server.

Chat Completions is the default. `--model-api responses` is experimental.
Discovery reads the model list without generating a response. A failed
request is never retried on a different API.

For sessions started with `--model-url`, `fast-agent --resume` reconnects to
the saved URL and checks for the exact model ID. If the endpoint moved or
requires authentication, [supply `--model-url` again](../models/providers/custom-endpoints.md#resume-a-session).

If the original server is gone, you can continue a `local` or `--model-url`
session on a different configured model. Pass `--model` **without** an endpoint
flag. This restores the conversation without contacting the old server or
applying its model settings:

```bash
fast-agent --resume --model my-saved-model
```

With `--local`, `--base-url` or `--model-url`, `--model` selects a model on
that server and must match the saved ID when resuming.

- `--model-url` cannot be combined with `--local`, `--base-url` or a comma-separated list of models.
- `--model-api`, `--model-auth` and `--model-api-key-env` require `--model-url`.
- `--model-auth` and `--model-api-key-env` are mutually exclusive. Prefer
  `--model-api-key-env` to keep the model token out of the process list.
  Neither flag affects MCP `--auth`.

See [Custom Endpoints](../models/providers/custom-endpoints.md) for server
detection, credential lookup, reasoning support and deployment examples.
