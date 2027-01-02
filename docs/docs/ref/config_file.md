---
title: Configuration Reference
description: Complete reference for fast-agent configuration settings
social:
  title: Configuration Reference
  tagline: Understand every setting in fast-agent configuration files.
  description: Understand every setting in fast-agent configuration files.
  alt: fast-agent social card — Configuration Reference
---


# Configuration Reference

**fast-agent** can be configured through the `fast-agent.yaml` file. Place it in the active fast-agent home (by default `./.fast-agent`) or pass an explicit path with `--config-path` (`-c`). For sensitive information, you can use `fast-agent.secrets.yaml` with the same structure - values from both files will be merged, with secrets taking precedence.

Configuration can also be provided through environment variables, with the naming pattern `SECTION__SUBSECTION__PROPERTY` (note the double underscores).

## Configuration File Location

fast-agent loads configuration from the active fast-agent home first, then from the current working directory if no home config exists. The home is selected by `--home`, `--workspace <path>/.fast-agent`, `FAST_AGENT_HOME`, or the default `./.fast-agent`. You can also specify a configuration file path or URI with the `--config-path` (`-c`) command-line argument.

## General Settings

```yaml
# Default model for all agents
default_model: "gpt-5-mini?reasoning=low"  # Format: provider.model_name with optional query params

# Optional namespaced model references (configured under model_references and
# used via exact tokens like $system.fast)
model_references:
  system:
    fast: "gpt-5-mini?reasoning=low"
    plan: "claude-sonnet-4-6"

# Number of times to retry transient LLM API errors (falls back to FAST_AGENT_RETRIES env)
llm_retries: 2

# Execution engine (only asyncio is currently supported)
execution_engine: "asyncio"

# Base directory for fast-agent runtime data
home: ".fast-agent"

# Persist git repository provenance in session snapshots and trace exports
git_aware: false
```

### Session history

--8<-- "_generated/session_history_config_snippet.md"

`session_history` controls session persistence. Sessions use the v9 journal
under `.fast-agent/sessions-v9/` on both POSIX and Windows.
`go --atif2 PATH` disables session saving for that run, even if `session_history` is true.
Add `--atif2-with-session` to record both a session and an [ATIF v2 trace](../guides/atif.md).

`session_history_window` limits resume completions and ordinal selection
(e.g. `/session resume 1`). It does not delete old sessions. Use
`session_history_window: 0` for an unlimited window. See [Sessions](../guides/sessions.md)
for migration, rewind and explicit journal maintenance.

You can [export a saved session as an agent trace](../guides/agent-traces.md) or
[an ATIF v1.8 trajectory](../guides/agent-traces.md#export-atif-v18).
[ATIF v2 recording](../guides/atif.md) works even when session history is off.

### Programmatic tool calling (PTC)

[PTC (Code Mode)](../guides/ptc.md) is included in the core install from **0.10.53**, using the bundled
`python-monty` engine (`pydantic-monty`). It exposes tools as async Python functions
behind `exec_sandbox`, allowing the model to filter and aggregate results in code
rather than sending every result back into its context.

When PTC is enabled, `{{ptcInstructions}}` places batching guidance in the
[system prompt](../agents/instructions.md). If the template omits this variable,
fast-agent appends the guidance instead.

Enablement precedence (highest first):

1. CLI `--ptc`, `--ptc-search` or `--ptc-all` to enable, or `--no-ptc` to disable.
2. Model query `ptc=on|true|off|false`, for example `glm53flash?ptc=off`.
3. YAML `ptc.enabled: true` or `false`.
4. On in supported local POSIX and Windows environments, with [model exceptions](#ptc-model-defaults).

On [native Windows](../guides/ptc.md#native-windows-experimental), PTC is
experimental. Use `--no-ptc` to disable it, including on resume. Direct Python file access
and `@persist` are unavailable.

Omit `ptc.enabled` or set it to `null` to use model defaults. Limits and tool
exposure settings are independent of enablement:

--8<-- "_generated/ptc_config_snippet.md"

[`ptc.literal_blocks`](../guides/ptc.md#passing-file-and-script-text) lets
`exec_sandbox` receive text separately from Python. `auto` enables it for
canonical PTC except on Bedrock or when reserved names conflict on resume.
Use `"off"` for the previous input format, or `"on"` to require literals.
Bedrock and legacy `profile` names do not support `"on"`. Quote these YAML values. The environment
equivalent is `PTC__LITERAL_BLOCKS=off` or `PTC__LITERAL_BLOCKS=on`.

`ptc.literal_example` selects the example shown to the model, not the
input format. The default is `file`. With a supported shell, `shell`
shows a shell example, `multiline` also recommends literals for every
multiline argument, and `multiline_edit` adds a two-key JSON example
when the built-in editor is available. For example, set
`PTC__LITERAL_EXAMPLE=multiline_edit` for a DeepSeek session.

`ptc.function_persistence` controls whether the model can
[save checked helpers by name](../guides/ptc.md#calling-a-helper-by-name).
It does not switch PTC on. Helpers require canonical names, type checking
and a local POSIX host.

- `auto` (default): enable `@persist` when compatible, unless the model opts
  out or an existing session tool already uses a helper name.
- `"off"`: disable `@persist`. To opt out across projects, set
  `PTC__FUNCTION_PERSISTENCE=off` in your shell. Explicit project YAML takes
  precedence over the environment.
- `session`: enable `@persist` even if the model opts out. Explicitly disabling
  PTC or type checking, or selecting profile names, conflicts with this setting.

[Local session resume](../guides/ptc.md#resuming-a-saved-helper) restores
verified definitions without running them. An explicit fork gets an independent
copy. New sessions start empty.

`~/.fast-agent/fast-agent.yaml` can contribute plugin settings and
[MCP shortcuts](../mcp/client-servers.md#global-shortcuts-for-connect). It isn't a general defaults layer for project configs. Selecting it
with `--home ~/.fast-agent` makes it the active home instead.

#### Sandbox environment

`os.environ` and `os.getenv()` see the same filtered snapshot on each `exec_sandbox`
call. File-read access provides `HOME` for `os.path.expanduser()`. With a local shell,
the snapshot also includes `USER` and `LOGNAME` when set, `FAST_AGENT_RUNTIME_HOME`
for the active home, and `HC_TERMINAL_ID` inside Herdr.

To include additional non-secret values for shell-enabled agents, set
`ptc.inherit_env: [PROJECT_NAME, BUILD_ID]`. Names are exact, not glob patterns.
Anything included is visible to the model. This does not restrict what a shell
command can access or change the environment of MCP servers.

#### Tool search

With the default `canonical` function names and `ptc.search: true`, built-ins and tools
also exposed directly stay listed in `exec_sandbox`. If the **combined size** of the
remaining Python stubs exceeds **32 KiB** (32,768 UTF-8 bytes), fast-agent defers all
of those stubs, not just the ones over the limit. The number of tools doesn't matter.

Deferred functions remain callable and are still type-checked by default. The model
can print the result of `search_tools()` in `exec_sandbox` to discover them:

| Call | Result |
| --- | --- |
| `await search_tools()` | Searchable sources and function counts |
| `await search_tools(server="github")` | One-line signatures for that source |
| `await search_tools(query="list issues")` | Ranked Python stubs with documentation when available; additional matches may appear as signatures to fit the result budget |

Set `ptc.search: false` to include all stubs upfront without changing whether PTC is
enabled. For a single run, `--ptc-search` enables PTC and forces deferral even for
small catalogs, while `--ptc-all` enables PTC with all stubs upfront. The temporary
`profile` naming mode does not support tool search.

The model sees searchable sources (for example `github: 91 functions`) in the
conversation rather than in the tool description, so connecting a server with
`/mcp connect` does not rewrite it.

`/tools` shows upfront and searchable functions. To give the model a definition yourself,
mention it in a prompt as `^tool:<name>`, use `/tools add <name>...`, or browse and pick
functions with `/tools select`.

In the [Live tool picker](terminal.md#select-tool-definitions), `☑` means you've
selected a definition for your next message. The dot on the right shows whether
the current stub is already in context (`●`) or not (`○`). The text picker uses
`[-]` for a signature already in context. You can still select it again.

Mentions work in interactive prompts (including
`#agent` messages, resolved against that agent), ACP clients, and `go --message` /
`--prompt-file`. A mention inside a sentence is sent as the function name in backticks;
mentions at the end of the prompt are removed from the text. Either way the definitions
are added to the message, and an unknown name stops the prompt from being sent. Agents
without PTC treat `^tool:` as ordinary text (or as a resource of an MCP server named `tool`).

#### PTC function names and tool exposure

Canonical PTC function names are saved with the session. If a tool disconnects or a
built-in is disabled, calling its old function raises a catchable `RuntimeError`.
The same tool can use its name again when it returns. Resume reports unresolved names.
In the Python API, `agent.ptc_bindings.functions` maps each saved Python name to its
origin and tool name. `(await agent.tool_surface()).programmatic.retired` lists the
currently unavailable names when PTC is enabled.

`direct_tools` keeps matching tools callable directly; `nested_tools` makes
matching tools code-only, with `direct_tools` taking precedence. The engine
is not configurable.

PTC vocabulary **v1** is independent of the model and its direct-mode profile.
With local shell access, every model gets the same keyword-only functions:

- `shell(command=..., working_directory=..., background=..., timeout=..., check=...)`.
  Only `command` is required. `background=True` starts a service; `check=True` waits
  and raises on failure. Shell results retain `stdout`, `stderr`, `exit_code`, `status`,
  `process_id`, and `truncated`. An explicit `timeout` is a **1–600 second hard
  deadline**, not a wait interval. Out-of-range values are rejected before launch;
  expiry kills the process group. For a slow build or test without a hard deadline,
  omit both `timeout` and `background`. If it is still running, repeat
  `process(action="wait", process_id=...)` until it finishes. Ending the session
  terminates unfinished foreground jobs. Reserve `background=True` for services
  that must survive session exit; it cannot be combined with `timeout`.
- `process(process_id=..., action=..., wait_sec=..., offset=..., limit=..., query=...)`,
  with the existing `list`, `status`, `wait`, `stop`, and `read_output` actions.
- `write_text_file` and `edit_file`. Use `write_text_file` for intentional
  whole-file writes. To create a file without overwriting, call `edit_file`
  without `old_string`. To edit, supply a unique exact match or set
  `replace_all=True` for all matches. Only `shell_execution.write_text_file_mode: off`
  disables both tools in PTC. Model edit preferences and `apply_patch` are
  direct-mode only.
- When ACP tool permissions are active, code uses the permission-checked
  `read_text_file`, `write_text_file`, and `edit_file` functions when enabled.
  Otherwise, code reads local files with `open()`/`pathlib` instead of
  `read_text_file`. Add `read_text_file` to `ptc.direct_tools` to keep it as a
  direct tool. In the sandbox, keep file I/O out of generator expressions.
  Use `f.readlines()` before `enumerate` or `zip`.
- `subagent`, `attach_media`, `get_resource`, `generate_image`, and `edit_image` keep their names when enabled.
  The code tool remains `exec_sandbox` (JSON `code` or freeform `input`).

Inside `exec_sandbox`, `await attach_media(source="frame.png")` stages the file for the
next model call immediately. Its return value is a receipt: printing, assigning or returning
it doesn't affect staging. The script status reports staged and failed attachments even if
the script later raises. A staged item isn't confirmation that the provider processed it.

By contrast, a function that returns an image, audio or binary resource as tool output
gives the script a `{"media_id": ...}` handle. Include the handle in the final expression
to show that media; printing it only shows the handle. You can return a list of selected
handles. Structured results carry handles in `content` alongside `structured_content`.

Return values are unchanged.
Local Python function tools annotated with a JSON type (`bool`, `int`, `float`, `None`,
`list[...]`, `dict[str, ...]` and unions of those) give code the value itself (`-> int`
gives `137`, not `"137"`), and their stubs declare that type. Other annotations, including
`str`, unions with `str`, `Annotated`, models, enums and dates, keep the text rules (JSON
text is parsed) and are typed `Any`. Structured results from FastMCP tools that
wrap a value as `{"result": ...}` are unwrapped; their stubs add `dict[str, Any]`,
the shape of a result that also carries media.
Built-ins keep their names on collision; user/MCP tools receive a `_tool` suffix
and a warning. Other Python identifier collisions are resolved deterministically.
A user function moved aside when installing `subagent` or harness tools retains
that installed alias for the lifetime of the agent, including a later switch to
direct mode; a fresh direct-mode agent still rejects reserved-name conflicts.

**Temporary comparison switch:** `ptc.function_names: profile` restores the previous
per-model PTC vocabulary for matched benchmarks; `canonical` is the default.
The temporary model query `ptc_names=profile|canonical` takes precedence over this
setting (for example `kimi?ptc=on&ptc_names=profile`), so benchmark routes can select
an arm without adding an environment variable. It does not enable PTC itself.
Profile mode retains the parent instruction/stub ordering and prose, including
historical `exec_tool` diagnostics; canonical fixes those diagnostics.
This switch is scheduled for removal after the naming evaluation, not a permanent
compatibility option. Direct mode is unaffected. For two or three releases, old
PTC names such as `bash`, `Shell`, `exec_tool`, `execute`, `poll_process`,
`terminate_process`, and `apply_patch` receive a type-error hint naming the
replacement; they are not hidden aliases.

`ptc.direct_tools: ["shell"]` exposes the canonical shell directly on every model
(and removes it from the sandbox, as with other `direct_tools` matches).
An old exact `["bash"]` selector is migrated to `shell` with a warning.
Use `/tools` to inspect the vocabulary version: `1` for canonical, `0` for the
temporary profile arm. Code-tool and result metadata carry
`fast-agent-ptc-vocabulary`; nested call records also carry `function` alongside
the dispatched `tool` name. JSON `--results` headers also record the actual
vocabulary and `ptc_functions`, including runs with no code calls.

This comparison measures the whole v1 contract, not names alone: non-GPT-6
profiles gain `working_directory` and hard `timeout`, `background` replaces
`run_in_background`, minimal-profile `description` is removed, and Grok/Qwen
adopt the aligned shell guidance. GPT-5.6/Sol/Terra lose extended shell/process
verification guidance and `apply_patch`; native profiles lose `cwd`,
`yield_after_idle_sec`, and `output_byte_limit`. Process lifecycle, default
auto-await behavior and program-facing return values are unchanged.
ACP local-shell users with persisted allows for old names will be prompted
once for `shell`; hooks still see the outer code tool. MCP tools merely named
`bash`/`Shell` no longer receive local-shell dict-result guidance.

!!! warning "Local execution only"
    PTC does not yet support Docker, remote, ACP-owned terminal/filesystem or
    custom execution environments. A model default falls back to direct tools there; an
    explicit `--ptc`, `--ptc-search`, `--ptc-all`, `ptc=on` or
    `ptc.enabled: true` is rejected. On POSIX, when local shell/filesystem
    access is enabled, sandbox file operations access the host working directory directly;
    this is not a filesystem sandbox. ACP sessions with tool permissions enabled
    disable these direct file operations; pure code and permission-checked tool
    calls remain available.

PTC is decided when a session starts and stays fixed for it: when the model is
attached (including `/model`, which starts a new session) and, for ACP, when the
client's terminal or filesystem is bound. A resumed session keeps the setting it was
saved with unless overridden by `--ptc` or `--no-ptc` on Windows. Where PTC cannot be
served, it falls back to direct tools with a warning.

See the [PTC example](https://github.com/evalstate/fast-agent/tree/main/examples/ptc)
for a runnable demonstration.

#### PTC model defaults

--8<-- "_generated/ptc_model_defaults.md"

### History compaction defaults

History compaction defaults are generated from `fast_agent.config.CompactionSettings`:

--8<-- "_generated/compaction_config_snippet.md"

Relative `compaction.prompt` file paths are resolved from the loaded config file's directory. If
`FAST_AGENT_HOME` points at a home config, the path is relative to that home config file; it is not
resolved from the process current working directory.

`llm_retries` defaults to `2` and is the preferred way to control retry attempts. If unset in
config, the `FAST_AGENT_RETRIES` environment variable is used as a fallback.

### Provider TLS trust

`provider_tls_trust` controls CA selection for:

- Responses providers (OpenAI, Codex, DeepSeek, Meta, xAI and OpenResponses),
  including secure WebSockets where supported.
- OpenAI-compatible Chat Completions, including Azure OpenAI and dedicated
  Hugging Face endpoints and their authenticated context-window discovery.
- Anthropic Messages, both direct and Claude on Vertex AI.
- Copilot inference (Chat Completions, Messages and Responses, including secure
  WebSockets).

This setting covers model requests, not the Azure or Google credential libraries,
native Google GenAI, Copilot login and image uploads, MCP, or `--model-url`
catalog lookup. Plain HTTP endpoints do not follow redirects; configure the final
HTTPS endpoint directly. The setting does not apply to a proxy serving a plaintext
HTTP origin.

```yaml
provider_tls_trust: auto  # auto (default), system, or certifi
```

- `auto` uses system trust. On Linux only, if the system CA store is **absent**,
  fast-agent uses the packaged `certifi` bundle and logs a warning. Existing but
  empty, broken or inaccessible stores do not authorize fallback.
- `system` never substitutes the packaged bundle. Use this for deployments that
  intentionally remove public roots, since a removed store can look like a minimal image.
- `certifi` explicitly uses the packaged public roots **instead of** system roots.

Copilot ignores ambient CA overrides to keep its broker credentials isolated.
For other covered providers, `SSL_CERT_FILE` or `SSL_CERT_DIR` takes precedence
over all three modes (file first). Use an OpenSSL-hashed directory for `SSL_CERT_DIR`.
A blank or invalid override does not enable fallback. For a private CA or TLS-inspecting
proxy, configure the required CA bundle rather than selecting public roots. Recreate
the provider after changing trust settings.

A certificate rejection ends the request without a retry or change of roots.
For `tls_verification`, check the issuer, hostname, certificate dates and system clock.
For `tls_configuration`, check that the selected CA file or directory is readable
and contains the intended certificates.

### MCP TLS trust

Remote MCP clients (Streamable HTTP, SSE and OAuth) independently use automatic
CA selection. On Linux they use `certifi` only when the system store is absent,
never after a certificate rejection. Ordinary clients honor `SSL_CERT_FILE` and
`SSL_CERT_DIR`. With `disallow_private_networks`, the DNS-pinned transport ignores
environment proxies and CA overrides, including on redirects. This transport is
also used for bounded document downloads. Stdio connections do not use TLS.

### Prompt-cache warming defaults

Prompt-cache warming defaults are generated from `fast_agent.config.CacheWarmSettings`:

--8<-- "_generated/cache_warm_config_snippet.md"

## Namespaced Model References

Use `model_references` to create exact-token model references such as `$system.fast` and reuse them in
`default_model`, `--model`, environment overrides, and agent card `model` fields.
Use [`fast-agent model setup`](../models/index.md#set-a-model-reference) to edit
assignments interactively, or `/model references` to inspect them during a chat.

```yaml
default_model: "$system.fast"

model_references:
  system:
    fast: "gpt-5-mini?reasoning=low"
    plan: "claude-sonnet-4-6"
```

Notes:

- Model reference tokens must match this form exactly: `$<namespace>.<key>` (for example `$system.fast`).
- Model references can point to other model references (recursive expansion is supported with cycle detection).
- If a model reference cannot be resolved, fast-agent logs a warning and falls back to the next
  lower-precedence configured model source (explicit model → CLI → config → environment).
  This warning is emitted through the normal logger/event pipeline and may be surfaced in UIs.
- If no model resolves, interactive startup opens the picker. Unattended runs must supply an
  AgentCard/decorator model, `--model`, `FAST_AGENT_MODEL`, or `default_model`.
- If a selected model is not a model reference token (doesn't start with `$`), normal validation behavior
  applies.

## Model Overlays

Model overlays are home-local named model entries stored under the active home.

Files are loaded from:

- `model-overlays/*.yaml`
- `model-overlays.secrets.yaml`

Use overlays when you want a short local token such as `qwen-local` to carry:

- a provider
- a wire model name
- a custom `base_url`
- auth settings
- request defaults
- local metadata for picker/display use

Example overlay manifest:

```yaml
name: qwen-local
provider: openresponses
model: unsloth/Qwen3.5-9B-GGUF
connection:
  base_url: http://localhost:8080/v1
  auth: none
defaults:
  temperature: 0.8
  top_p: 0.95
  max_tokens: 2048
metadata:
  context_window: 75264
  max_output_tokens: 2048
picker:
  label: Qwen local
  description: Imported from llama.cpp
  current: true
```

Once present, the overlay name can be used anywhere a model string is accepted:

```yaml
default_model: "qwen-local"
```

or:

```yaml
model_references:
  system:
    fast: "qwen-local"
```

For a complete guide, see [Model Overlays](../models/model_overlays/).

--8<-- "_generated/execution_environments_reference.md"

## Runtime Environment Variables

- `FAST_AGENT_DISABLE_UV_LOOP=1`: Disable uvloop even if installed (non-Windows). By default, uvloop is used when available.
- `FAST_AGENT_SESSION_FORMAT` no longer selects a store. Remove this setting from old launch scripts. See [upgrading older sessions](../guides/sessions.md#resume-or-import-an-older-session).

### Workspace and persistence

`git_aware` adds best-effort git provenance to persisted sessions and exported traces. When enabled and the session working directory is inside a git repository, fast-agent records the repository root, commit, capture time, branch, dirty state, GitHub `owner/repo` when available, and a sanitized `origin` remote URL. The first captured state is kept as `started`; later saves update `current`.

`home` sets the base folder for local fast-agent data such as skills, sessions, and permission history. You can also override this per run with `fast-agent --home <path>`, or choose a workspace with `fast-agent --workspace <path>` and let the home default to `<workspace>/.fast-agent`. Use `--no-home` for ephemeral runs that intentionally skip home-based side effects.

### History Compaction

When a conversation grows large, fast-agent can compact older turns into a single checkpoint summary, freeing context while preserving the work done so far. The summary is produced by the agent's own model and inserted into history as a clearly-marked message (shown as `compacted` in the visible transcript); the most recent turns are kept verbatim.

--8<-- "_generated/compaction_settings_reference.md"

You can also compact on demand:

- `/compact` &mdash; compact now, showing the before/after context usage.
- `/compact <instructions>` &mdash; steer the summary (for example, `/compact focus on the database migration`).
- `/compact preview` &mdash; show what would be kept and dropped, without calling the model.
- `/compact prompt` &mdash; print the active summarization prompt.

The pre-compaction history is archived to a `compacted_*.json` file in the session directory so the original conversation is never lost.

### Prompt-cache warming

`cache_warm` controls keep-warm requests during tool waits and idle pauses.
Automatic warming is bounded by `max_minutes` after the agent's last own model request;
`/warm [minutes]` starts an explicit idle-prompt window.

--8<-- "_generated/cache_warm_settings_reference.md"

See [Prompt-cache warming](../guides/cache_warming.md) for provider behaviour, commands,
diagnostics, and costs.

## Model Providers

### Anthropic

```yaml
anthropic:
  api_key: "your_anthropic_key"  # Optional; can also use ANTHROPIC_API_KEY or Anthropic SDK credentials
  base_url: "https://api.anthropic.com/v1"  # Optional, only include to override
  reasoning: auto  # Adaptive models: auto/low/medium/high/max. Budget models: integer tokens or off.
  structured_output_mode: auto  # auto (default), json, or tool_use
  web_search:
    enabled: false
    max_uses: 3  # Optional, must be > 0
    allowed_domains: ["example.com"]  # Optional; mutually exclusive with blocked_domains
    # blocked_domains: ["tracking.example"]
    user_location:  # Optional
      type: approximate
      city: "London"
      country: "UK"
      region: "England"
      timezone: "Europe/London"
  web_fetch:
    enabled: false
    citations_enabled: false
    max_uses: 3  # Optional, must be > 0
    max_content_tokens: 4096  # Optional, must be > 0
    allowed_domains: ["example.com"]  # Optional; mutually exclusive with blocked_domains
    # blocked_domains: ["ads.example"]
```

Anthropic authentication uses this precedence:

1. `anthropic.api_key` in fast-agent config/secrets.
2. `ANTHROPIC_API_KEY`.
3. Anthropic SDK credential discovery, including `ANTHROPIC_AUTH_TOKEN`, Anthropic profiles
   (`ANTHROPIC_PROFILE` / `ANTHROPIC_CONFIG_DIR` / active profile), and workload identity
   federation environment variables.

This means `api_key` is no longer required when Anthropic SDK credentials are available.

Anthropic models fall into three groups:

- **No reasoning support**: `reasoning` is ignored with a warning.
- **Budget-based thinking** (older models): defaults to a 1024 token budget. Set `reasoning` to a
  budget integer or disable with `"0"`/`off`/`false`. You can also pass `low`/`medium`/`high`/`max`,
  which map to preset budgets.
- **Adaptive thinking** (e.g. `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`): defaults
  to `auto` (provider-chosen). Use effort levels (`low`/`medium`/`high`/`max`, plus `xhigh` where
  advertised) to set `output_config.effort`. Fixed thinking budgets are deprecated for these models;
  Opus 4.7+ additionally supports `task_budget` for model-visible agent-loop budgets.

For budget models, the reasoning budget must be lower than `max_tokens` (fast-agent raises
`max_tokens` if needed).

Structured outputs default to JSON schema for newer models that support the
`structured-outputs-2025-11-13` feature and are compatible with reasoning. Older models fall back to
`tool_use` structured output, which is **not compatible** with reasoning (fast-agent disables
reasoning for tool-forced structured outputs). Override with `structured_output_mode: json` or
`structured_output_mode: tool_use` as needed.

Legacy `thinking_enabled` and `thinking_budget_tokens` settings are deprecated and ignored.

Anthropic built-in web tools can also be toggled per run in the model string:

- `claude-opus-4-6?web_search=on&web_fetch=on`
- `sonnet?web_search=off`

Allowed values: `on`/`off` (also accepts `true`/`false`, `1`/`0`).

### OpenAI

```yaml
openai:
  api_key: "your_openai_key"  # Can also use OPENAI_API_KEY env var
  base_url: "https://api.openai.com/v1"  # Optional, only include to override
  reasoning: "medium"  # Optional unified reasoning setting where supported
```

For OpenAI Responses API models, use the `responses` section below. The
Responses-family `web_search` block is also supported for `openresponses`,
`codexresponses`, and `metaai` provider sections.

Responses-family providers can also be toggled per run in the model string:

- `responses.gpt-5?web_search=on`
- `openresponses.openai/gpt-oss-120b:groq?web_search=on`
- `codexresponses.gpt-5.3-codex?web_search=off`
- `metaai.muse-spark-1.3?web_search=on`

Allowed values: `on`/`off` (also accepts `true`/`false`, `1`/`0`).

### Responses (OpenAI Responses API)

```yaml
responses:
  api_key: "your_openai_key"  # Can also use OPENAI_API_KEY env var
  base_url: "https://api.openai.com/v1"  # Optional, only include to override
  reasoning: "medium"  # Optional default reasoning setting
  text_verbosity: "medium"  # Optional: low | medium | high
  transport: "sse"  # sse | websocket | auto
  web_search:
    enabled: false
    tool_type: web_search  # web_search | web_search_preview
    search_context_size: medium  # Optional: low | medium | high
    allowed_domains: ["openai.com"]  # Optional, max 100 domains
    external_web_access: false  # Optional, only for tool_type=web_search
    user_location:  # Optional
      type: approximate
      city: "Minneapolis"
      region: "Minnesota"
      country: "US"
      timezone: "America/Chicago"
```

`web_search` can be toggled per run in the model string:

- `responses.gpt-5-mini?web_search=on`
- `responses.gpt-5-mini?web_search=off`
- `responses.gpt-5.3-codex?transport=ws`

WebSocket transport allows incremental follow-ups and, on GPT-6 models,
[Live steering](../models/providers/openai.md#steering-in-live). SSE queues input instead.

Only GPT-6.3 Astra supports [Persistent reasoning](../models/providers/openai.md#persistent-reasoning).
Set `responses.reasoning: persistent` with `responses.gpt-6.3-astra` for **metered API**
usage or `codexresponses.reasoning: persistent` with `codexresponses.gpt-6.3-astra`
for **Codex subscription** usage. Explicit effort in a model string or alias wins.

### Azure OpenAI

```yaml
# Option 1: Using resource_name and api_key (standard method)
azure:
  api_key: "your_azure_openai_key"  # Required unless using DefaultAzureCredential
  resource_name: "your-resource-name"  # Resource name in Azure
  azure_deployment: "deployment-name"  # Required - deployment name from Azure
  api_version: "2024-10-21"  # Optional API version
  default_headers:
    Ocp-Apim-Subscription-Key: "${AZURE_OPENAI_API_KEY}"
  # Do NOT include base_url if you use resource_name

# Option 2: Using base_url and api_key (custom endpoints or sovereign clouds)
# azure:
#   api_key: "your_azure_openai_key"
#   base_url: "https://your-endpoint.openai.azure.com/"
#   azure_deployment: "deployment-name"
#   api_version: "2024-10-21"
#   default_headers:
#     Ocp-Apim-Subscription-Key: "${AZURE_OPENAI_API_KEY}"
#   # Do NOT include resource_name if you use base_url

# Option 3: Using DefaultAzureCredential (for managed identity, Azure CLI, etc.)
# azure:
#   use_default_azure_credential: true
#   base_url: "https://your-endpoint.openai.azure.com/"
#   azure_deployment: "deployment-name"
#   api_version: "2024-10-21"
#   default_headers:
#     Ocp-Apim-Subscription-Key: "${AZURE_OPENAI_API_KEY}"
#   # Do NOT include api_key or resource_name in this mode
```

Important configuration notes:
- Use either `resource_name` or `base_url`, not both.
- When using `DefaultAzureCredential`, do NOT include `api_key` or `resource_name` (the `azure-identity` package must be installed).
- When using `base_url`, do NOT include `resource_name`.
- When using `resource_name`, do NOT include `base_url`.
- `default_headers` can be used with any option to pass API management headers.
- The model string format is `azure.deployment-name`

### DeepSeek

```yaml
deepseek:
  api_key: "your_deepseek_key"  # Can also use DEEPSEEK_API_KEY env var
  base_url: "https://api.deepseek.com"  # Optional, only include to override
```

See the [DeepSeek provider guide](../models/providers/deepseek/) for model
selection, reasoning, web search, structured output, and stateless Responses
behavior.

### Google

```yaml
google:
  api_key: "your_google_key"  # Gemini Developer API; can also use GOOGLE_API_KEY
  vertex_ai:                 # Optional settings for google-vertex.* models
    project_id: "my-cloud-project"
    location: global
```

Omit `vertex_ai` if you only use the Developer API. The native Google provider
doesn't use Google's `/openai` compatibility endpoint; leave `base_url` unset
to use the SDK's default endpoint. Vertex uses ADC, not the API key above.
See [Vertex AI setup](../models/providers/vertex.md)
for sign-in, configuration precedence, and troubleshooting.

### xAI (Grok)

```yaml
xai:
  api_key: "your_xai_key"  # Can also use XAI_API_KEY env var
  base_url: "https://api.x.ai/v1"  # Optional, defaults to this value
  # image_upload_mode: inline  # Default: public_url
  # image_upload_ttl_seconds: 86400  # 1 hour to 30 days
```

### MetaAI

```yaml
metaai:
  api_key: "${META_AI_API_KEY}"
  base_url: "https://api.meta.ai/v1"  # Optional, defaults to this value
  default_model: "muse-spark-1.3"
  web_search:
    enabled: false
    search_context_size: medium  # Optional: low | medium | high
    user_location:  # Optional approximate locale bias
      type: approximate
      country: "GB"
```

MetaAI search grounding can also be toggled per run with
`metaai.muse-spark-1.3?web_search=on`. See the
[MetaAI provider guide](../models/providers/metaai/) for supported media,
interactive toggles, and search-result behavior.

### Groq

```yaml
groq:
  api_key: "your_groq_key"  # Can also use GROQ_API_KEY env var
  base_url: "https://api.groq.com/openai/v1"  # Optional, defaults to this value
```

### Aliyun (Qwen via OpenAI-compatible API)

```yaml
aliyun:
  api_key: "your_aliyun_key"  # Provide via secrets/env as appropriate
  base_url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"  # Optional, defaults to this value
```

### Hugging Face (Inference Providers)

Omit `hf.api_key` to use the [selected Hub identity](../models/providers/huggingface.md#choosing-a-hub-identity).
Setting `api_key: "${HF_TOKEN}"` explicitly overrides `--agent-profile` and
`HF_PROFILE` for inference.

```yaml
hf:
  base_url: "https://router.huggingface.co/v1"  # Optional
  default_provider: null  # Optional: groq, fireworks-ai, cerebras, etc.
  image_max_dimension: 2048
  image_reencode_min_bytes: 300000
  max_request_bytes: 10485760
```

`default_provider` overrides `HF_DEFAULT_PROVIDER` for router requests
[without a provider suffix](../models/providers/huggingface.md#choose-a-model).

The [HF router image limits](../models/providers/huggingface.md#inline-images-and-the-request-size-limit)
apply when fast-agent constructs a request, not to the saved attachments.
Set a field to `null` to disable that step:

- `image_max_dimension` limits the longest side in pixels.
- `image_reencode_min_bytes` sets the threshold for recompressing images.
  Transparent images stay PNG.
- `max_request_bytes` limits the request body. fast-agent replaces the oldest
  images first. If this field is omitted, `HF_MAX_REQUEST_BYTES` accepts a
  byte count, `none` or `0` (disabled).

Dedicated endpoints use [image count limits](../models/providers/additional.md#images-per-prompt)
instead. If you know the limit, set `hf.max_prompt_images` alongside `hf.base_url`.

### Generic (Ollama, etc.)

```yaml
generic:
  api_key: "ollama"  # Default for Ollama, change as needed
  base_url: "http://localhost:11434/v1"  # Default for Ollama
```

### OpenRouter

```yaml
openrouter:
  api_key: "your_openrouter_key"  # Can also use OPENROUTER_API_KEY env var
  base_url: "https://openrouter.ai/api/v1"  # Optional, only include to override
```

### TensorZero

```yaml
tensorzero:
  base_url: "http://localhost:3000"  # Optional, only include to override
```

See the [TensorZero Quick Start](https://tensorzero.com/docs/quickstart) and the [TensorZero Gateway Deployment Guide](https://www.tensorzero.com/docs/gateway/deployment/) for more information on how to deploy the TensorZero Gateway.

### AWS Bedrock

```yaml
bedrock:
  region: "us-east-1"  # Required - AWS region where Bedrock is available
  profile: "default"   # Optional - AWS profile to use (defaults to "default")
```

AWS Bedrock uses standard AWS authentication through the boto3 credential provider chain. You can configure credentials using:

- **AWS CLI**: Run `aws configure` to set up credentials (AWS SSO recommended for local development)
- **Environment variables**: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` (for temporary credentials)
- **IAM roles**: Use IAM roles when running on EC2 or other AWS services
- **AWS profiles**: Use named profiles with the `profile` setting or `AWS_PROFILE` environment variable

Additional environment variables:
- `AWS_REGION` or `AWS_DEFAULT_REGION`: Override the region setting
- `AWS_PROFILE`: Override the profile setting

The model string format is `bedrock.model-id` (e.g., `bedrock.amazon.nova-lite-v1:0`)

## MCP Server Configuration

MCP Servers are defined under the `mcp.servers` section:

`mcp.servers` contains preconfigured aliases. AgentCards may additionally declare
runtime targets via `mcp_connect`; those are resolved at startup and do not need
to be prelisted here.

The MCP section contains server defaults, client behavior, diagnostics, and
named servers:

```yaml
mcp:
  defaults:
    protocol_mode: auto
    reconnect_on_disconnect: true
    include_instructions: true
  client:
    auto_sampling: true
    max_consecutive_wakes: 100  # 0 = no limit
  diagnostics:
    enabled: true
    timeline:
      steps: 20
      step_seconds: 30
  servers:
    githubcopilot:
      target: "https://api.githubcopilot.com/mcp/"
      load_on_start: false
      auth:
        oauth: true

    filesystem:
      target: "@modelcontextprotocol/server-filesystem /workspace"
      load_on_start: false
```

The `mcp.servers` map key is the canonical server name used by agents and
workflows. Omit `name` from the server block; if present, it must match the map
key.

Each server may use either `target` shorthand or expanded source fields:

```yaml
mcp:
  servers:
    shorthand:
      target: "@modelcontextprotocol/server-filesystem /workspace"
      load_on_start: false
    expanded:
      transport: http
      url: "https://demo.hf.space"
```

`target` cannot be combined with the expanded source fields `transport`, `url`,
`command`, `args`, or `connector_id`. Non-source settings such as `headers`,
`auth`, `protocol_mode`, `load_on_start`, and `auto_connect` may accompany it.

- `auto_connect` (default `false`) selects this client server for the primary
  interactive `fast-agent go` agent. It works in both project and global config.
- `load_on_start` (default `true` for project servers) controls whether a selected
  server starts immediately. `false` defers connection even with `auto_connect: true`.
  Imported global shortcuts stay detached unless they explicitly opt in with
  `auto_connect: true`.

You can [save an ad-hoc connection](../mcp/client-servers.md#save-an-ad-hoc-connection)
from **F5 → MCP Config** without restarting the current transport. The **HTTP header**
and **Environment** fields save [variable references](#environment-variables)
under `headers` and `env`, respectively.

`target` must be a pure target string. Do not embed fast-agent CLI flags
(`--auth`, `--oauth`, `--timeout`, etc.) inside `target`; use structured fields
like `headers` and `auth` instead.

`mcp.defaults` applies `protocol_mode`, `reconnect_on_disconnect`, and
`include_instructions` only when omitted from a server. `mcp.client` contains
client behavior such as `auto_sampling`. `max_consecutive_wakes` is the number
of wake-up turns in a row, from [MCP Events](../mcp/events.md) and
[MCP Tasks](../mcp/tasks.md), after which an idle agent is no longer woken until
you type a turn; `0` means no limit. `mcp.diagnostics` controls diagnostics
collection and timeline display.

See [Migrate MCP configuration](../mcp/migration.md) for the legacy path
migration command.

### Provider-managed remote MCP

Use `management: provider` when you want the model provider to execute a remote
MCP server directly instead of having fast-agent connect to it as a local MCP
client.

```yaml
mcp:
  servers:
    stripe:
      management: provider
      transport: "http"
      url: "https://mcp.stripe.com"
      access_token: "${STRIPE_TOKEN}"
      description: "Stripe official MCP"
      defer_loading: true  # OpenAI Responses hint; ignored by Anthropic
```

Provider-managed remote MCP is supported only for:

- `anthropic`
- `responses`

It is not available for `codexresponses`, Codex OAuth aliases, `openresponses`,
`openai`, `google`, `anthropic-vertex`, or other providers.

Rules for provider-managed remote MCP servers:

- Must be URL-based remote servers (`http` or `sse`)
- `url` is required unless using an OpenAI Responses connector
- Use `access_token` for bearer auth when needed
- `command`, `args`, `env`, `cwd`, `headers`, `auth`, and `roots` are not supported
- `defer_loading` is only used by the OpenAI `responses` provider

When a provider-managed server is attached to an agent/card:

- `tools.<server_name>` must use exact tool names only
- wildcard tool filters are not supported
- `prompts.<server_name>` and `resources.<server_name>` filters are not supported

```yaml
mcp:
  servers:
    stripe:
      management: provider
      transport: "http"
      url: "https://mcp.stripe.com"
      access_token: "${STRIPE_TOKEN}"

agents:
  billing:
    model: "responses.gpt-5-mini"
    servers: ["stripe"]
    tools:
      stripe: ["customers_create", "customers_retrieve"]
```

### OpenAI Responses connectors

The OpenAI `responses` provider can also manage OpenAI hosted connectors. Use
`connector_id` instead of `url`:

```yaml
mcp:
  servers:
    dropbox:
      management: provider
      connector_id: connector_dropbox
      access_token: "${DROPBOX_OAUTH_ACCESS_TOKEN}"
      description: "Dropbox connector"
      defer_loading: true
```

Connector rules:

- Supported only by the OpenAI `responses` provider
- Set exactly one of `url` or `connector_id`
- `connector_id` must be one of the connector IDs supported by the installed OpenAI SDK
- `access_token` is required
- Omit `transport`, `url`, `command`, `args`, `env`, `cwd`, `headers`, `auth`, and `roots`
- `defer_loading: true` enables server-side lazy tool loading

```yaml
mcp:
  servers:
    # Example stdio server
    server_name:
      transport: "stdio"  # "stdio", "sse", or "http"
      command: "npx"  # Command to execute
      args: ["@package/server-name"]  # Command arguments as array
      read_timeout_seconds: 60  # Optional timeout in seconds
      # HTTP transport only:
      # http_timeout_seconds: 30        # Overall HTTP timeout (seconds). If unset, uses MCP SDK default (30s).
      # http_read_timeout_seconds: 300  # Per-read timeout for streaming (seconds). If unset, uses MCP SDK default (300s).
      ping_interval_seconds: 30  # Optional ping interval; <=0 disables (default: 30)
      max_missed_pings: 3  # Optional; consecutive missed pings before marking failed (default: 3)
      env:  # Optional environment variables
        ENV_VAR1: "value1"
        ENV_VAR2: "value2"
      sampling:  # Optional sampling settings
        model: "gpt-5-mini"  # Model to use for sampling requests

    # Example Stremable HTTP server
    streamable_http__server:
      transport: "http"
      url: "http://localhost:8000/mcp"
      read_transport_sse_timeout_seconds: 300  # Timeout for HTTP/SSE connections
      http_timeout_seconds: 300  # Overall HTTP timeout (StreamableHTTP)
      http_read_timeout_seconds: 300  # Read timeout (StreamableHTTP)
      headers:  # Optional HTTP headers
        Authorization: "Bearer ${MCP_TOKEN}"
      auth:  # Optional authentication
        oauth: true
      include_instructions: true  # Whether to include instructions in {{serverInstructions}}
      events:  # Optional MCP Events subscriptions, started when the agent is first used
        - name: "job.status_changed"
          arguments: {job_id: "abc123"}
          wake: false  # true starts a turn in an idle agent
          delivery: push  # or poll; left out, push is used when the event type offers it

    # Example SSE server
    sse_server:
      transport: "sse"
      url: "http://localhost:8000/sse"
      read_transport_sse_timeout_seconds: 300  # Timeout for SSE connections
      headers:  # Optional HTTP headers
        Authorization: "Bearer ${MCP_TOKEN}"
      auth:  # Optional authentication
        oauth: true


    # Server with roots
    file_server:
      transport: "stdio"
      command: "command"
      args: ["arguments"]
      roots:  # Root directories accessible to this server
        - uri: "file:///path/to/dir"  # Must start with file://
          name: "Optional Name"  # Optional display name for the root
          server_uri_alias: "file:///server/path"  # Optional, for consistent paths
```

Ping settings are optional and configured per server. `ping_interval_seconds` defaults to 30 seconds (<=0 disables), and `max_missed_pings` defaults to 3.

## Skills Configuration

Configure skill directories and marketplace registries:

```yaml
skills:
  # Override default skill directories
  directories:
    - ".fast-agent/skills"
    - "~/my-custom-skills"

  # Available skill registries (marketplaces)
  marketplace_urls:
    - "https://github.com/fast-agent-ai/skills"
    - "https://github.com/huggingface/skills"
    - "https://github.com/anthropics/skills"
```

| Setting | Description | Default |
|---------|-------------|---------|
| `directories` | List of directories to search for `SKILL.md` files | `.fast-agent/skills`, `.agents/skills`, `.claude/skills` |
| `marketplace_urls` | List of skill registries for `/skills add` | fast-agent, Hugging Face, and Anthropic registries |

See [Agent Skills](../guides/skills/) for more information on using skills.

## Command Plugin Configuration

Enable installed command plugins and configure plugin registries:

```yaml
plugins:
  enabled:
    - usage-tracker
    - edit-assistant
  marketplace_urls:
    - "https://github.com/fast-agent-ai/card-packs"
  config:
    usage-tracker:
      show_cost: true
      show_perf: false
```

| Setting | Description | Default |
|---------|-------------|---------|
| `enabled` | Plugin names to load from the active fast-agent home's `plugins/` directory | `[]` |
| `marketplace_url` | Single plugin registry for `fast-agent plugins add` | fast-agent card-packs registry |
| `marketplace_urls` | Ordered plugin registries | fast-agent card-packs registry |
| `config` | Namespaced plugin-specific configuration, keyed by plugin name | `{}` |

Plugin registries configure direct plugin operations such as
`fast-agent plugins add` and `fast-agent plugins update`. Required plugins for a
card pack are resolved from the marketplace that supplied that pack, not
necessarily from these plugin registry settings. If you publish a custom card
pack that declares `plugins.required`, include matching `command_plugins`
entries in the same marketplace file as the pack.

Plugin-specific settings belong under `plugins.config.<plugin-name>`. The shape
inside each plugin's namespace is owned by that plugin.

Global plugins are layered separately from the active fast-agent home. When
`FAST_AGENT_HOME` is set, plugin names enabled in
`$FAST_AGENT_HOME/fast-agent.yaml` are merged with the active project config,
including when `--home <dir>` selects a different active fast-agent home. If
`FAST_AGENT_HOME` is not set, `~/.fast-agent/fast-agent.yaml` is used as the
global plugin layer when it exists. The same file can provide
[MCP shortcuts](../mcp/client-servers.md#global-shortcuts-for-connect).
Global plugins load from the global `plugins/` directory, and
project-enabled plugins load from the active fast-agent home's `plugins/`
directory. Project plugin commands override global commands with the same name,
and inline `commands:` entries override both.
See [Command Plugins](../agents/plugins/) for install, update, and card-pack
usage.

## OpenTelemetry Settings

Install `fast-agent-mcp[otel]` before setting `otel.enabled` to `true`.
See [OpenTelemetry setup](open_telemetry.md#install-the-tracing-extra) for CLI
and Python installation instructions.

```yaml
otel:
  enabled: false  # Enable or disable OpenTelemetry
  service_name: "fast-agent"  # Service name for tracing
  otlp_endpoint: "http://localhost:4318/v1/traces"  # OTLP endpoint for tracing
  console_debug: false  # Log spans to console
  sample_rate: 1.0  # Sample rate (0.0-1.0)
```

Third-party SDK instrumentation can record request content and exception traces
before fast-agent handles an error. The redaction of fast-agent TLS diagnostics
does not apply to those spans. Leave `otel.enabled` off if you cannot export that data.

## Terminal Display Settings

Choose how [Live](../guides/tui.md#choose-a-terminal-view) starts under `tui`.
For rendering options such as code wrapping, see [Logging Settings](#logging-settings).

```yaml
tui:
  live_mode: fullscreen  # Or scrollback for native terminal history on POSIX
  detail: clean          # Or compact, standard, or detailed
```

`live_mode` selects fullscreen or scrollback on POSIX. Windows uses fullscreen.
`detail` sets the starting
[View Mode](terminal.md#working-in-live) for interactive Live sessions.
`TUI__LIVE_MODE` and `TUI__DETAIL` supply values for settings not explicitly
set in the loaded YAML. For example, `TUI__DETAIL=compact` shows completed-turn
receipts alongside the default summaries. Changes made with **F3**, **Shift+F3** or `/view` last for
the current session only.

The CLI `--live-mode` option overrides `live_mode`. One-shot prompts use
the [one-shot display rules](go_command.md#terminal-display).

## Logging Settings

Run `fast-agent config display` to edit console and Markdown output. The form
shows which file you're editing and explains the selected field at the bottom.
Press **Tab** to move, **Space** to toggle a switch, **Ctrl+S** to save or
**Esc** to cancel.

![Display Settings shows the config file, rendering options and help for Theme File](../assets/tui/display-settings.png)

```yaml
logger:
  type: "file"  # "none", "console", "file", or "http"
  level: "warning"  # "debug", "info", "warning", or "error"
  progress_display: true  # Enable/disable progress display
  path: "fast-agent-log.jsonl"  # Explicit path to log file (for "file" type)
  batch_size: 100  # Events to accumulate before processing
  flush_interval: 2.0  # Flush interval in seconds
  max_queue_size: 2048  # Maximum queue size for events
  
  # HTTP logger settings
  http_endpoint: "https://logging.example.com"  # Endpoint for HTTP logger
  http_headers:  # Headers for HTTP logger
    Authorization: "Bearer token"
  http_timeout: 5.0  # Timeout for HTTP logger requests
  
  # Console display options
  show_chat: true  # Show chat messages on console
  show_tools: true  # Show MCP Server tool calls on console
  truncate_tools: true  # Truncate long tool calls in display
  enable_markup: true # Disable if outputs conflict with rich library markup
  enable_prompt_marks: true # Emit OSC 133 prompt marks in supported terminals
  streaming: "markdown"  # "markdown", "plain", or "none"
```

When `logger.path` is omitted, file logging writes to
`<fast-agent-home>/fast-agent-log.jsonl`. Under `--no-home`, it falls back to
`<current-working-directory>/fast-agent-log.jsonl`. Explicit relative paths continue to resolve
from the process current working directory.

Responses websocket failures emit an error-level structured event,
`Responses websocket attempt failed`, through this logging path, including failures
recovered by the transport's bounded reconnect. File logging persists these events
as JSONL even at `level: "error"`; they do not depend on a completed assistant
response or ATIF export. Logging disabled with `type: "none"` does not persist them.

The `fast-agent.responses-websocket-failure/v2` payload includes an allowlisted
`error_code` (`null` when absent, `unknown` for unrecognized codes), `stream_started`,
connection ages at request start and failure in seconds (`null` when unknown),
reuse status, and `reconnect_eligible`. Ages use the connection manager's monotonic
clock. Eligibility describes the existing single transport reconnect only, not
outer provider retries; `websocket_attempt` / `websocket_max_attempts` distinguish
that bound from the provider `call`, `attempt`, and `max_attempts` counters.
When a stream ends without a completion event, v2 adds how it ended (otherwise
`null`):

- `close_kind`: one of `close_frame_received`, `no_close_frame` (the peer dropped
  the connection without a WebSocket close frame), `close_code`, `no_close_code`
  or `unknown`.
- `close_code`: the numeric close code, if any.
- `events_seen`: the number of frames received.
- `last_event_types`: up to the last five frame types. Responses event names are
  kept, Copilot's untyped header frame is recorded as `headers`, and anything else
  becomes `other` or `untyped`.
- `seconds_since_request` and `seconds_since_last_frame`.

The diagnostic contains no error text, headers, URLs, request/response bodies,
prompts, or credentials. It does not change retry or timeout policy.

The raised error's message is more detailed but is not persisted by this event. It
lists the recent frames, including header names and `*request-id*` header values
that match a strict identifier pattern, which are useful when contacting the
provider. The exception also exposes `last_frame`, the raw last frame (at most
16 KiB), for programmatic inspection. It is never logged.

## MCP Diagnostics Settings

```yaml
mcp:
  diagnostics:
    enabled: true
    timeline:
      steps: 20
      step_seconds: 30  # seconds per bucket; strings like "30s" and "2m" also work
```

## Skills Settings

```yaml
skills:
  directory: null  # Override the default skills directory
```

## Shell Execution Settings

Use `fast-agent config shell` to edit timeouts and preview limits. It uses the
same [form controls](../mcp/elicitations.md#form-controls) as `config display`.

```yaml
shell_execution:
  tool_profile: auto  # Direct mode: select the model's catalog profile; PTC uses shell + process
  timeout_seconds: 90
  warning_interval_seconds: 30
  interactive_use_pty: true  # Use PTY for interactive prompt shell commands
  output_byte_limit: 16000  # Explicit value; omit for catalog/default selection, null for auto
  running_output_byte_limit: 6000  # Preview for still-running commands (1/8 head, 7/8 tail); null = normal preview
  retain_truncated_output: true
  retained_output_max_bytes: 2097152  # Per shell process
  durable_output_max_bytes: 2097152  # Per persistent stdout/stderr/combined log
  retained_output_temp_directory: null  # Optional parent directory
  process_poll_max_wait_seconds: 260  # Default keeps prompt caches warm; range: 1–3600
  foreground_auto_await_max_seconds: 30  # Total runtime; range: 0–3600; 0 disables
  managed_process_poll_history_folding: auto  # auto | on | off
```

`tool_profile` controls the **direct-mode** contract. `auto` selects the catalog
contract: for example Grok/Qwen3.8 use `shell`, GPT-6 uses freeform `shell`,
DeepSeek uses `Shell`, and the generic fallback is `bash`. All use unified
`process` unless the `native` profile is selected. Canonical PTC instead always
uses the vocabulary above, regardless of this setting.
Use `process(action="list")` to list retained managed processes in creation
order; `process_id` is required for `status`, `wait`, and `stop`.

Set `tool_profile` explicitly to `minimal_process`, `grok_shell`, `luna_exec`,
`freeform_shell`, or `native`
to override automatic selection, including after runtime model switches.
`native` remains a compatibility escape hatch for the legacy `execute`,
`poll_process`, and `terminate_process` schemas. All profiles use the same
managed-process runtime.

When `output_byte_limit` is omitted, a model-catalog override is used when
available, followed by the global 16,000-byte default. An explicit positive
value always wins. Set the field to `null` to use automatic sizing from model
output-token metadata.

In `fast-agent config shell`, use **Tab** to reach these fields and **Ctrl+U**
to clear a prefilled value. Press **Ctrl+S** to save or **Esc** to cancel.

| Field | Leave blank | Enter a value |
| --- | --- | --- |
| **Output Byte Limit** | Omit the setting to use the catalog or global default | `0` saves `null` for automatic sizing. A positive number sets an explicit byte limit. |
| **Running Output Byte Limit** | Save `null` to use the normal preview for running commands | Enter at least `256` bytes. The default is `6000`. |

`running_output_byte_limit` changes the preview of a command that is still running
(it outlasted the foreground wait, or a `process` wait/status returned it running):
an eighth of the budget from the start of the unread output and the rest from the end,
at most `output_byte_limit`. This applies to both session-managed and persistent
processes. An explicit `process` preview `limit` takes precedence; `null` disables
the running-specific policy. Completed commands keep the normal preview for their
new, unread output; completion does not replay earlier omitted output.
Session-managed output is retained when `retain_truncated_output` is enabled and a
preview is shortened, subject to `retained_output_max_bytes`. Persistent processes
retain logs subject to `durable_output_max_bytes`.

In PTC, `show(r)` prints a summary of the bounded capture, including capture loss
(`truncated=True`), and `show(r, pattern="error|fail")` searches both stderr and stdout.
Summarising with `show()` does not itself retain output: short command output may
have no `process(action="read_output")` backing log. If further inspection may be
needed, use `await store("result", r)` and recover it in a later call with
`r = await load("result")`. This preserves the returned capture, not bytes already
dropped by capture or retention limits.

When `retain_truncated_output` is enabled, fast-agent creates a private
session-scoped directory and lazily writes a `0600` file only when a shell
result exceeds its model-facing preview. The truncation notice includes the
temporary path so the model can inspect selected ranges or search the complete
output. Each process is limited by `retained_output_max_bytes`; retained files
are removed when the shell runtime closes.

`durable_output_max_bytes` separately caps each persistent process
`stdout.log`, `stderr.log`, and combined `output.log`. Fast-agent continues
draining child pipes after a log reaches the cap and reports the excess as
dropped output, preventing verbose persistent commands from filling the
filesystem or blocking on full pipes.

`foreground_auto_await_max_seconds` is the maximum total foreground runtime,
measured from shell process start, during which a finite command remains in its
original shell tool call. Commands retain the initial no-output and
total-runtime yield checks (10 and 30 seconds by default); after either check,
the runtime waits only for the remaining total budget. If the command finishes
before the deadline, its final result is returned without a model turn spent
scheduling a process wait. Reaching the deadline returns the live,
session-scoped process to the model and does not stop it. Explicit background
commands and explicit hard timeouts are unchanged. Set the value to `0` to
return live foreground processes at the initial yield boundary.

The 30-second default matches the initial total-runtime yield and keeps longer
commands model-interruptible. It still lets shorter commands finish in their
original shell call without a model turn spent scheduling a process wait.

`process_poll_max_wait_seconds` caps a single model-initiated managed-process
wait. The 260-second default returns each wait while provider prompt caches are
still warm (a hung or long process then costs a cached poll rather than blocking
the model for up to an hour); longer work is followed with repeated waits, which
fold in history when quiet. Model requests above the ceiling are clamped. Unless
the ceiling is set explicitly, a longer model wait period (catalogue, overlay or
`poll_period`) raises it; an explicit ceiling is authoritative and a longer
`poll_period` is rejected instead of being silently reduced.

See [Foreground auto-await and outer-budget-aware process waits](shell_runtime_budgeting.md)
for the model-interruptibility tradeoff, external-deadline integration gap,
proposed budget-aware semantics, telemetry, and acceptance tests.

`managed_process_poll_history_folding` controls whether repetitive quiet
managed-process polling exchanges are collapsed before the next model call:

- `auto` enables folding only for models whose metadata marks the behavior as
  validated.
- `on` forces folding for every model.
- `off` preserves every poll exchange in model history.

## Image Generation Settings

Configure defaults for the built-in `generate_image` and `edit_image` tools (enabled via `--image-gen`, `--image-gen-model`, or `image_gen` in an AgentCard):

```yaml
image_gen:
  # Default model spec (also supports ?complexity=high or ?resolution=2k)
  model: codexresponses.gpt-image-2.6-flare
  # Directory for auto-saved images (defaults to <environment_dir>/images)
  output_dir: .fast-agent/images
  # Optional OpenAI GPT-Image-2.6 complexity default: low | medium | high
  complexity: medium
  # Optional resolution default: 1k | 2k (xAI Imagine) or 1k | 2k | 4k | 8k (Google Nano Banana; 8k requires gemini-nano-banana-3)
  resolution: 2k
```

An explicit image model or provider shorthand (for example, `--image-gen=xai`)
overrides `image_gen.model`. If neither is set, fast-agent uses the main
model's provider when supported. Otherwise it picks the first available
credential in this order:

| Provider shorthand | Default image model | Credentials |
| --- | --- | --- |
| `codex` | `codexresponses.gpt-image-2.6-flare` | `fast-agent auth provider login codex` |
| `openai` | `openai.gpt-image-2.6-flare` | `OPENAI_API_KEY` |
| `xai` | `xai.grok-imagine-image-2.0` | `fast-agent auth provider login xai` or `XAI_API_KEY` |
| `google` or `nano-banana` | `google.gemini-nano-banana-3` | `GOOGLE_API_KEY` |

To pin a different model, use its full name, for example
`--image-gen-model codexresponses.gpt-image-2.6-sunburst`.

## LLM Retries

```yaml
llm_retries: 2
```

### Runaway reasoning

Exact repetition detection is on by default for all models using fast-agent's
Chat Completions or Responses adapters, including Codex, xAI and OpenResponses.
It checks exposed reasoning even when reasoning display is off. It never
requests hidden reasoning.

- Chat Completions checks reasoning deltas and non-streaming fallbacks.
- Responses checks `response.reasoning_text.delta` events within a single
  output item and content part, over SSE or WebSocket. It does **not** scan
  summaries, encrypted reasoning or final snapshots for loops. A provider
  exposing only summaries can still qualify for [reasoning exhaustion
  recovery](#reasoning-exhaustion-recovery).

```yaml
repetition_guard:
  enabled: true
  max_replacements: 3
  recover_reasoning_exhaustion: true
```

The guard checks for exact repetition every 128 Unicode characters and at
the end of a continuous run. In reasoning, it detects patterns of 1–64
characters repeated across 4,096 characters. Patterns of 65–8,192
characters must repeat for **at least 32,768 characters and 24 full
cycles**. For example, a 2,000-character pattern must repeat across
48,000 characters. The guard doesn't catch paraphrases.
Visible prose is checked only for short patterns and never interrupted.
Structured answers, prompts, tool arguments and tool results aren't scanned.

On a reasoning match, fast-agent discards the uncommitted response. It first
retries unchanged, then adds a temporary user-role recovery note, then replaces
that note with a different one. The notes never enter conversation history.
Completed tools are not rerun. These replacements can incur additional
charges, independently of `llm_retries`. The fourth match ends the call with
`repetition_exhausted`. If replay is unsafe (for example, an ACP client may
already have received output), the call stops with `repetition_unsafe_replay`
instead. Closing a local stream does not prove the provider stopped billing.

On Responses, the guard won't replay requests that use hosted tools, stored
responses, background execution, a server-side conversation or a continuation
(`previous_response_id` or Codex turn state). Once the stream shows a tool
call or refusal, the guard leaves it alone. WebSocket replacements use a fresh
connection so temporary recovery notes never become a continuation prefix.

`max_replacements` accepts 0–3. Set it to `0` to detect and stop without
retrying. Set `enabled: false` or `REPETITION_GUARD__ENABLED=false` to
disable the guard globally. Use `RequestParams(repetition_guard=False)` for
one request, for example if long exact repeats are intentional or an endpoint
puts cumulative snapshots in Chat delta fields. A request cannot override a
global disable. Applications consuming non-retractable output can wrap calls
in `fast_agent.llm.repetition.prevent_repetition_replay()`.

With ATIF v2 capture, each observed call has its own agent step. Interrupted
steps record `error.code: repetition`; the `ai.fast-agent` extension includes
the generation, hint index and match location, not the discarded text.
Partial usage is a lower bound and missing usage is unknown.

### Reasoning exhaustion recovery

**On by default.** When a model spends its output budget on reasoning
alone, fast-agent can retry once, even if the model never repeated itself.
To disable only this retry and keep exact repetition detection, set this in
`fast-agent.yaml`:

```yaml
repetition_guard:
  recover_reasoning_exhaustion: false
```

Or set the environment variable:

```bash
export REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION=false
```

This applies to streamed Chat Completions and Responses. All of these
conditions must hold:

- the repetition guard is enabled with `max_replacements` of at least 1;
- the first attempt offers local tools, sets no explicit `max_tokens`,
  `max_completion_tokens` or `max_output_tokens`, and asks for no structured output;
- Chat Completions ends with `length` after exposed reasoning, or Responses
  ends with `status: incomplete` and `incomplete_details.reason: max_output_tokens`;
- there is no visible answer or tool call;
- the provider reports complete usage with at least 65,536 completion tokens
  (including reasoning) and at most 16 tokens outside reasoning;
- the request can be replayed safely.

On Responses, a limit supplied by the model catalog is not an explicit cap.
Setting the same value yourself still disables this retry.

The retry adds a temporary user-role note asking for a brief, concrete next
step. The note never enters conversation history. Recovery happens at most
once per request; a second length stop is returned as `MAX_TOKENS`. Both
calls keep their usage and cost, so the retry can incur additional charges.

When the option is off, fast-agent still classifies the stop. An ATIF step
records `length_recovery_skip: recovery_disabled` only when the response
would otherwise have qualified. Other exclusions keep their own reasons
(for example `explicit_limit`, `no_tools` or `token_threshold`). See
[ATIF output-limit diagnostics](../guides/atif.md#diagnose-an-output-limit).

## Example Full Configuration

```yaml
default_model: "gpt-5-mini?reasoning=low"

# Model provider settings
anthropic:
  api_key: API_KEY

responses:
  api_key: API_KEY
  reasoning: "high"

# MCP servers
mcp:
  servers:
    fetch:
      transport: "stdio"
      command: "uvx"
      args: ["mcp-server-fetch"]
      
    filesys:
      transport: "stdio"
      command: "uvx"
      args: ["mcp-server-filesystem"]
      roots:
        - uri: "file://./data"
          name: "Data Directory"

# Logging configuration
logger:
  type: "file"
  level: "info"
  path: "logs/fast-agent-log.jsonl"
```

## Environment Variables

All configuration options can be set via environment variables using a nested delimiter:

```
ANTHROPIC__API_KEY=your_key
OPENAI__API_KEY=your_key
LOGGER__LEVEL=debug
```

Environment variables take precedence over values in the configuration files. For nested arrays or complex structures, use the YAML configuration file.

The `fast-agent.yaml` file supports referencing environment variables inline using the `${ENV_VAR}` syntax. When the configuration is loaded, any value specified as `${ENV_VAR}` will be automatically replaced with the value of the corresponding environment variable. This allows you to securely inject sensitive or environment-specific values into your configuration files without hardcoding them.

For example:

```yaml
openai:
  api_key: "${OPENAI_API_KEY}"
```

In this example, the `api_key` value will be set to the value of the `OPENAI_API_KEY` environment variable at runtime.
