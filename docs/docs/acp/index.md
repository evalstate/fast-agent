---
social:
  tagline: Use fast-agent with ACP-compatible editors and agent clients.
  title: Agent Client Protocol
  description: Use fast-agent with ACP-compatible editors and agent clients.
  alt: fast-agent social card — Agent Client Protocol
---


# Agent Client Protocol

**`fast-agent`** has comprehensive support for Zed Industries [Agent Client Protocol](https://zed.dev/acp). 

Why use **`fast-agent`**?:

- Robust, native LLM Provider infrastructure, with Streaming and Structured outputs.
- Comprehensive MCP and Agent Skills support, including Tool Progress Notifications and Sampling.
- Build custom, multi-agent experiences in a few lines of code.

## Features

| Feature | Support | Notes |
|---------|---------|-------|
| Modes   | ✅ | Each defined Agent appears as a _Mode_ |
| Tool / Workflow Progress | ✅ | MCP Tool Progress and Agent Workflow Progress updates |
| Agent Plan | ✅ | Iterative Planner reports progress using [Agent Plan](https://agentclientprotocol.com/protocol/agent-plan) |
| Cancellation | ✅  | LLM Streaming Cancellation |
| Multimodal | ✅ | Support for Images  | 
| Slash Commands | ✅ | Save, Load, Status and Clear/Clear Last message |
| File System / Terminal | ✅ | `-x` enables native tools. Add `--acp-client-tools` to delegate supported operations to the editor. |
| MCP Servers | ✅ | Client-supplied servers are scoped to the session. Configured servers can be shared. |
| Sessions | ✅ | List, load with replay, and resume without replay (when storage is enabled) |
| Provider sign-in | ✅ | Local readiness check and setup guidance; Codex terminal sign-in on supported clients |

ACP MCP commands distinguish inventory, status, configured attachment, and
ad-hoc connection:

- `/mcp list` lists attached and configured-but-detached servers.
- `/mcp status` shows detailed MCP connection status.
- `/mcp attach <name>` attaches a configured registry entry.
- `/mcp connect <target>` connects an ad-hoc target.
- `/connect <name|target>` attaches a configured name or connects an ad-hoc target.

## Getting Started

### First launch and provider sign-in

Configure your editor to launch `uvx fast-agent-acp` over stdio. With no model or agent card
configured, the launcher answers locally with setup instructions. It does not select a paid model,
run tools, start MCP servers, or save the prompt. Your client may keep its own history.
Invalid explicit settings are still errors.
Use `--model passthrough` for an echo-only transport check.

Choose a model with `--model`, `FAST_AGENT_MODEL`, or `default_model` in `fast-agent.yaml`.
Then configure the corresponding credentials **outside chat**:

- **Codex** (`codexplan`): use the editor's Codex sign-in action if offered. Otherwise run
  `uvx fast-agent-acp auth provider login codex` in a separate terminal under the same account
  and credential store. An unexpired Codex CLI sign-in takes precedence; use `codex login`
  to update that profile.
- **API keys**: set the provider variable in the environment **of the launched agent** or use
  `fast-agent.secrets.yaml`. GUI apps may not inherit your shell environment. Don't paste a key
  into a prompt, a slash command, or an editor launch descriptor.

After changing credentials or model settings, **restart the editor's agent process** and
explicitly resend your message. A failed turn is not retried automatically. On a configured
agent, `/setup` and `/login` (no arguments) report local readiness and next steps for the
selected mode. `/status auth` concerns **tool permissions**, not model login.

For client authors: after initialization, `auth/status` checks the default route without making
a model request or refreshing a token. `authenticated` means credentials are configured locally,
not that the provider has accepted them. The other states are `not_required`, `unauthenticated`
and `unknown`. A confirmed rejection can change the state via `auth/status_update`.
The dedicated `fast-agent-acp` launcher can advertise a Codex OAuth terminal method when the
client sets `auth.terminal` (separate from tool `terminal`). Append the advertised
`--acp-login codex` to the launch arguments, then reconnect after successful exit.
Do not call `authenticate` for a terminal method.

### Trying Toad

With [Toad](https://github.com/batrachianai/toad) and `fast-agent-acp` on your `PATH`,
run one of these commands from your project directory. Quote the **whole agent command**
so its options go to fast-agent, not Toad.

```bash
toad acp "fast-agent-acp --model passthrough"  # Echo only; no credentials needed
toad acp "fast-agent-acp --model codexplan -x"  # Codex with shell and file tools
```

Toad 0.6.20 may append “The agent failed to start” to a prompt error even after connecting.
Read the error above it or send `/setup` in the same session. For a saved conversation,
start `toad` without `acp`, press **Ctrl+R** on Home, select the session and press **Enter**.
Running `toad acp` again starts a new conversation.

### Customizing Agents

See [Customizing Agents](customizing_agents/) for building ACP-aware agents, slash commands, and controlling the ACP Mode display name/description.

## No Install Quick Start

Use one of these launch commands after configuring the corresponding credential:

```bash
uvx fast-agent-acp@latest --model kimi                       # HF_TOKEN
uvx fast-agent-acp@latest --model "gpt-5-mini?reasoning=low"  # OPENAI_API_KEY
uvx fast-agent-acp@latest --model sonnet                     # ANTHROPIC_API_KEY
```

Tip: Use `uvx fast-agent-acp check` to help diagnose issues.

The [default system prompt](../agents/instructions/) will read `AGENTS.md` if present. Use `/status system` to check.

Note: OAuth keys are stored in your keyring, so `check` may prompt to read the credential store.

Security note: ACP runs as a local agent process started by an ACP-compatible client. An `HF_TOKEN`
configured in the ACP process environment is a server-side credential for model and MCP calls; it is
not an inbound web authentication gate. For public HTTP deployments that should require Hugging Face
auth before tool execution, use the MCP or A2A server transports with `FAST_AGENT_SERVE_OAUTH=huggingface`.

For example, with `HF_TOKEN` available to Zed:

```json
{
    "agent_servers": {
        "fast-agent-uvx": {
            "command": "uvx",
            "args": ["fast-agent-acp@latest", "--model", "kimi"]
        }
    }
}
```

### Hugging Face Inference ACP (`hf-inference-acp`)

`hf-inference-acp` is a dedicated ACP agent for Hugging Face Inference Providers (built on `fast-agent-mcp`).

- Run: `uvx hf-inference-acp@latest`
- To use a [saved Hub identity](../models/providers/huggingface.md#choosing-a-hub-identity), run `uvx hf-inference-acp@latest --agent-profile reviewer` or set `HF_PROFILE=reviewer` in the client's environment.
- Setup mode (the default when no Hugging Face credential is available) includes: `/set-model` (lists suggested models when called with no args), `/login`, `/check`
- `/set-model` accepts `alias`, `hf.<org>/<model>[:provider]`, or `<org>/<model>` (auto-adds `hf.` and can display available providers)

### Installing 

```bash
uv tool install -U fast-agent-mcp
```

The ACP Server can then be started with the `fast-agent-acp` command. Custom agents can be started with `uv run <agent.py> --transport acp`.

## Sessions

Each session has its own conversation, working directory and client-supplied MCP server
definitions. When restoring a **live** session, keep an existing server's definition unchanged.
Use a new name or restart the agent process before restoring with different settings for that
name. A different session can use the same name with different settings.

`session/list` without a directory lists sessions in known stores, not every
workspace on disk. Supply an absolute `cwd` to look up a particular workspace after restart.
`session/load` replays visible messages and tool calls for the selected agent without running
them again. `session/resume` restores state without replaying the transcript.
The server speaks ACP v1 and does not accept `systemPrompt` overrides.

## Shell and File Access

By default, **`fast-agent`** keeps its native built-in tools in ACP mode — when shell mode is
enabled with `-x` / `--shell`, commands, filesystem reads/edits (`edit_file`/`apply_patch`), and
programmatic tool calling (PTC) run natively in `fast-agent` rather than delegating to ACP
client-advertised `fs` or `terminal` capabilities.

If you want to opt into ACP client filesystem and terminal delegation (for example, editor
"follow-along" file access and client terminal tabs), pass `--acp-client-tools`:

```bash
fast-agent-acp --model kimi -x --acp-client-tools
```

The same option is available when using the generic server command:

```bash
fast-agent serve --transport acp --model kimi -x --acp-client-tools
```

You can also enable this in `fast-agent.yaml` (and override it per run with `--no-acp-client-tools`):

```yaml
acp:
  use_client_tools: true
```

When `--acp-client-tools` is enabled alongside `-x`, you can still keep `fast-agent`'s local shell
runtime instead of delegating to the ACP client's terminal capability by passing
`--prefer-local-shell` (or setting `shell_execution.prefer_local_shell: true`).

When a client provides only one filesystem operation, only that read or write tool is
exposed through delegation. An unsupported counterpart does not silently use the local
disk. Separate native tools such as `edit_file` or `apply_patch` may still be available.

### Session working directories

Relative native file paths and delegated file and terminal paths start at the ACP session's
working directory, not the directory that launched fast-agent. The local shell also defaults to
the session directory, unless the agent card configures a shell `cwd`: a relative configured
directory is based on the session directory, and an absolute one is used as written. A shell tool
that accepts a per-call `cwd` can override that default; its relative values are based on the session
directory. These rules also apply to detached agents in the session. They do not rebase remote
execution environments. **A working directory is not a sandbox**: absolute paths, `..` and shell
commands can access other locations allowed to the agent process.

## Permissions

By default, ACP asks before running shell commands, file operations and MCP tools, including
calls made through programmatic tool calling (PTC). Reading configured skills and asking you for
input do not require a separate approval. Inspect the command and resolved targets before approving.
The built-in file and shell previews show targets, not file bodies or environment values.
If your client does not show enough detail to evaluate a request, reject it.
When permissions are enabled, use the checked file tools inside PTC; direct Python host file access
via `open()` or `pathlib` is disabled.

- **Allow Once / Reject Once** applies to just this invocation. The next call asks again.
- **Always Allow / Never Allow** covers the **source and tool name**, not a specific path,
  command, server URL or argument. Decisions are stored in `auths.md` under the fast-agent
  home (normally `.fast-agent` in the workspace). A shared `--home` shares these rules across
  sessions **even in different workspaces**. Use `/status auth` to inspect them and
  `/status authreset` to clear them.
- `--no-permissions` explicitly skips approval and allows direct PTC file access where supported.
  Only use it with trusted tools and workspaces. It is not required for an ephemeral session.

### `--no-home` in ACP mode

Use `fast-agent-acp --no-home` (or `fast-agent serve --transport acp --no-home`) for ephemeral runs.

- Create a session and send prompts normally. The conversation stays in memory.
- The client won't see `session/list`, `session/load` or `session/resume` as available capabilities.
- Session slash commands are disabled.
- Tool calls still prompt, with one-time options only. Existing `auths.md` grants are ignored and
  no new grants are saved. This does not disable logging or prevent an approved tool from writing files.

Use `--no-home` on its own. It conflicts with `--home` and `--resume`.

## Structured Outputs

Experimental support for returning [Structured Outputs](../guides/structured-outputs/#acp-agent-client-protocol) is available.
