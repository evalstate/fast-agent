---
social:
  title: Plugins
  tagline: Add slash commands and post-turn displays to fast-agent.
  description: Add slash commands and post-turn displays to fast-agent.
  alt: fast-agent social card — Plugins
---

# Plugins

Plugins package reusable slash commands such as `/html-summary`, `/peek`, or
`/edit-last`, post-user-turn displays, or both. They install into the active
project or global fast-agent home under `plugins/` and are enabled by name from
that scope's configuration file.

```yaml
plugins:
  enabled:
    - session-html
    - edit-assistant
```

Install a plugin from the configured plugin registry (installs globally by
default; pass `--project` to install only in the active project):

```bash
fast-agent plugins add session-html
fast-agent plugins add session-html --project
```

From an interactive fast-agent session, `/plugins add` makes the scope
explicit. If you omit it, fast-agent prompts with **global** as the default:

```text
/plugins add session-html
/plugins add session-html --global
/plugins add session-html --project
```

Global plugins are available across projects. Project plugins are available
only in the active project and override global plugins with the same name.
Plugin listings use one combined project-then-global index. Update commands use
the same indices and can be filtered without renumbering:

```text
/plugins update
/plugins update --check
/plugins update --global
/plugins update 4 --global
/plugins update --project
```

Manage installed plugins:

```bash
fast-agent plugins list
fast-agent plugins update
fast-agent plugins update --check
fast-agent plugins remove session-html
```

`fast-agent plugins list` shows each installed plugin, the slash commands it
adds, and any configured key bindings from the plugin manifest.

Use `--registry` to point at a local or remote marketplace:

```bash
fast-agent plugins --registry ./marketplace.json add session-html
```

Plugin registries are used for direct plugin installs and updates. Card-pack
dependencies use the card-pack registry that supplied the selected pack; see
[Card Packs](#card-packs) for the coupling rule.

### Bundles and update notices

Marketplaces can group plugins into `plugin_bundles`. Install a whole bundle in
one step; plugins that are already installed are just enabled:

```bash
fast-agent plugins add --bundle recommended
```

The first time `fast-agent go` starts interactively with no plugins installed,
it offers the `recommended` bundle once (globally). The question is not asked
again after you answer it, and never in CI, non-TTY or `--message` runs.

The daily startup update check also reports installed plugins whose published
contents changed, comparing each marketplace entry's `path_oid` with the
version you installed (one fetch, no git). Updates whose `requires_fast_agent`
is not met are listed with the fast-agent version they need. `--no-update-check`
disables these checks and the bundle offer.

## Global Plugins

Global plugin installs write to `FAST_AGENT_HOME` when it is set; otherwise
they use `~/.fast-agent`. The plugin is enabled in that directory's
`fast-agent.yaml`:

```bash
FAST_AGENT_HOME=~/.fast-agent fast-agent plugins add session-html
```

When `FAST_AGENT_HOME` is set, plugin names from
`$FAST_AGENT_HOME/fast-agent.yaml` are merged with the active fast-agent home,
including when you run with `--home <dir>`. If `FAST_AGENT_HOME` is not set,
`~/.fast-agent/fast-agent.yaml` is used as the global plugin layer when it
exists.

The global file contributes `plugins` and [on-demand MCP servers](../mcp/client-servers.md#global-shortcuts-for-connect).
Other settings come from the active config. Global plugins are loaded from the global
`plugins/` directory, while project plugins are loaded from the active
environment's `plugins/` directory. This allows a central set of slash commands
to be available across projects while still letting each project enable
additional plugins.

If the same plugin is enabled globally and in the project, only the project
copy supplies commands, tools, and `post_user_turn`. Removing or renaming a
command in the project copy does not bring back the old global command.
`tool_call_review` is different: the global reviewer stays active unless the
project copy declares its own reviewer.

When different plugins register the same command, the project command wins.
Inline `commands:` entries in the active config override both.

Plugin-specific configuration can be stored under `plugins.config`:

```yaml
plugins:
  enabled:
    - usage-tracker
  config:
    usage-tracker:
      show_cost: true
      show_perf: false
```

Plugins can read their namespaced configuration from
`ctx.settings.plugins.config` and fall back to defaults when it is missing.

## Plugin Manifests

A plugin is a directory containing `plugin.yaml`:

```yaml
schema_version: 1
name: session-html
version: 0.1.2
requires_fast_agent: ">=0.7.0"  # optional; published to the marketplace
description: Generate local HTML summaries of the current conversation.
commands:
  html-summary:
    description: Write a clickable HTML summary of the current conversation
    input_hint: "[agent-name] [output.html] [--serve] [--port N]"
    handler: ./peek_commands.py:html_summary
```

Handlers use the same async command-action API as inline `commands:` entries.
Relative handler paths resolve from the plugin directory, so published plugins
can be moved between environments without editing command paths.

A plugin tool accepting `ctx: PluginToolContext` can check `ctx.local_shell_enabled`
before launching local commands. It is false without shell access or when execution
is delegated to a remote or client runtime. This is a capability signal for trusted
plugins, not a sandbox for plugin code.

### Post-user-turn display hooks

Manifest schema v2 adds one optional display hook:

```yaml
schema_version: 2
name: price-calculator
version: 0.1.0
description: Display estimated cost for the last turn and current session.
hooks:
  post_user_turn: ./price_calculator.py:display_cost
```

`post_user_turn` runs once after each successful top-level interactive user
turn. It does not run for quiet nested sends, failed turns, programmatic
`agent.send(...)` calls, or once per subagent. This boundary ensures parallel
workflows, tool loops, retries, and subagents contribute to one consolidated
display.

The handler may be synchronous or asynchronous. Return trusted Rich markup as
`str`, or `None` to display nothing:

```python
from fast_agent.plugins import PluginPostUserTurnContext


def show_calls(ctx: PluginPostUserTurnContext) -> str | None:
    if not ctx.turn_usage:
        return None
    return (
        f"[dim]Provider calls:[/dim] {len(ctx.turn_usage)} last · {len(ctx.session_usage)} session"
    )
```

Return `PluginPostUserTurnOutput` when terminal output and an external session
usage projection need to be controlled independently:

```python
from fast_agent.plugins import (
    PluginPostUserTurnContext,
    PluginPostUserTurnOutput,
)


def show_cost(
    ctx: PluginPostUserTurnContext,
) -> PluginPostUserTurnOutput | None:
    costs = [attempt.cost_usd for attempt in ctx.session_usage]
    if not costs or any(cost is None for cost in costs):
        return None
    total = sum(cost for cost in costs if cost is not None)
    return PluginPostUserTurnOutput(
        display=f"[dim]Cost:[/dim] ${total:.4f} session",
        session_usage=f"${total:.4f}",
    )
```

`PluginPostUserTurnOutput` fields are:

- `display` — trusted Rich markup rendered after the completed turn.
- `session_usage` — a string projected to the active Herdr pane's usage field;
  it is a no-op when fast-agent is not running inside Herdr.

When multiple enabled plugins return `session_usage`, handlers run in enabled
plugin order and the last reported value becomes the pane's displayed usage.
Use one session-usage producer when the value should be authoritative.

The context contains:

- `plugin_name` — manifest plugin name.
- `agent_name` — top-level agent selected by the user.
- `turn_usage` — canonical provider attempts for the completed user turn. The
  final attempt of each LLM request carries `timing` (`duration_ms`, `ttft_ms`,
  `time_to_response_ms`) as observed by the client; failed retry attempts and
  usage recorded by earlier fast-agent versions leave it `None`.
- `session_usage` — cumulative canonical provider attempts for the selected
  agent or parallel workflow.
- `session_id` — the active session's ID, or `None` if no session is active.
- `config` — the plugin's mapping from `plugins.config.<plugin-name>`.
- `turn_messages` — the completed turn from the selected agent's message history,
  starting at the user message. Managed-process polling may be folded; use
  `fast_agent.history.process_poll_fold_audit.restore_process_poll_history` to
  restore the exact archived poll exchanges, including their timing channels.

Handlers run in enabled-plugin order. A load or execution failure is logged and
does not fail the completed agent turn or prevent later display plugins from
running. Hooks require `schema_version: 2`; schema v1 remains supported for
command-only plugins.

### Tool-call review hooks

Manifest schema v3 adds a `tool_call_review` hook. It runs before an
assistant message's tool calls execute (MCP, shell, filesystem, function and
agent tools alike) and can deny any of them:

```yaml
schema_version: 3
name: tool-guard
version: 0.1.0
requires_fast_agent: ">=0.10.50"
description: Deny shell commands that delete files.
hooks:
  tool_call_review: ./guard.py:review
```

```python
from fast_agent.plugins import PluginToolCallReviewContext


def review(ctx: PluginToolCallReviewContext) -> dict[str, str] | None:
    return {
        call.id: "Deleting files needs the user's approval."
        for call in ctx.tool_calls
        if "rm " in str(call.arguments.get("command", ""))
    }
```

Return the denied call ids mapped to the error text the model receives as each
call's result, or `None` to let every call run. Denied calls never execute; the
others run as usual. The handler may be synchronous or asynchronous.

The context contains:

- `plugin_name`, `agent_name`, and `model` — the reviewing plugin and the agent
  and model making the calls.
- `instruction` — the agent's system prompt.
- `tools` — the tools offered to the model.
- `history` — the conversation before the request, as stored.
- `request` — the assistant message making the calls.
- `tool_calls` — `PluginToolCall(id, name, arguments)` for each call, named by
  the tool that will run: an unprefixed alias of an MCP tool (`delete_file`)
  is reported by its advertised name (`docs__delete_file`). Calls to
  unavailable tools are rejected before review.
- `config` — the plugin's mapping from `plugins.config.<plugin-name>`.

Reviewers run for every agent and subagent, in every mode (TUI, `--message`,
ACP, serve), in enabled-plugin order; each sees only the calls earlier
reviewers let through. Review fails closed: a reviewer that cannot be loaded,
raises, or returns anything other than a mapping or `None` denies every call it
was given. An enabled plugin whose manifest fails to load and mentions
`tool_call_review` counts as a reviewer that cannot be loaded, as does every
enabled plugin when its plugins directory cannot be read at all. With programmatic tool calling (`--ptc`), reviewers see the code
tool's call, not the tool calls made from inside the code. Reviewers are loaded
at the first tool call; restart fast-agent after enabling or updating one.

### Price calculator

The
[card-packs registry](https://github.com/fast-agent-ai/card-packs/tree/main/plugins/price-calculator)
includes a price calculator with a versioned catalog covering GPT-5.6, Kimi K3,
DeepSeek V4 Flash and Pro, Muse Spark, and Grok 4.3 through 4.6. Install and
enable it with:

```bash
fast-agent plugins add price-calculator
```

Use `/cost` for one rollup per top-level user turn, including explanatory
subagent or parallel-child ledgers. Use `/cost detail` for the provider-attempt
table with model, service tier, context band, token/cache partitions, and
estimated cost.

GPT-5.6 prompts above 272,000 tokens use the long-context table. Standard and
Flex prices are supported; Fast-tier calls are shown as unpriced until a Fast
price table is configured. Kimi K3, DeepSeek V4 Flash, and DeepSeek V4 Pro cache
writes are also shown as unpriced because their supplied tables do not specify
a cache-write rate. Unknown calls never count as zero: the display labels
partial totals with the number of unpriced model calls.

When running inside Herdr, fast-agent's standard pane metadata shows cumulative
session cost when every provider attempt has a known `cost_usd`. If any attempt
is unpriced, it falls back to cumulative input/output token counts rather than
presenting a partial cost as complete. A post-user-turn plugin can replace that
pane value for the current turn by returning
`PluginPostUserTurnOutput(session_usage=...)`.

## Build a Plugin

The easiest development loop is to create a local plugin directory, point a
local marketplace at it, and install from that marketplace:

```text
my-plugin/
  plugin.yaml
  commands.py
```

```yaml
# my-plugin/plugin.yaml
schema_version: 1
name: my-plugin
version: 0.1.0
description: Developer tools for my workflow.
commands:
  draft-reply:
    description: Draft a reply from the current conversation
    input_hint: "[tone]"
    handler: ./commands.py:draft_reply
    key: "c-x r"
```

```python
# my-plugin/commands.py
from fast_agent.command_actions import (
    PluginCommandActionContext,
    PluginCommandActionResult,
)


async def draft_reply(ctx: PluginCommandActionContext) -> PluginCommandActionResult:
    tone = ctx.arguments.strip() or "concise"
    last_message = ctx.message_history[-1] if ctx.message_history else None
    del last_message
    return PluginCommandActionResult(
        buffer_prefill=f"Draft a {tone} reply to the last user request."
    )
```

A local marketplace can live at the repository root:

```json
{
  "entries": [
    {
      "name": "my-pack",
      "description": "My local card pack.",
      "kind": "card",
      "repo_url": ".",
      "repo_path": "packs/my-pack"
    }
  ],
  "command_plugins": [
    {
      "name": "my-plugin",
      "description": "Developer tools for my workflow.",
      "repo_url": ".",
      "repo_path": "my-plugin"
    }
  ]
}
```

Install from the local marketplace:

```bash
fast-agent plugins --registry ./marketplace.json add my-plugin
```

For publication, add the plugin directory under the card-packs repository's
`plugins/` directory and add a `command_plugins` entry to its `marketplace.json`.

## Interactive pickers

When `ctx.run_sheet` is available, prefer a native Live sheet. Both scrollback and
fullscreen own input, layout, and redraws for the lifetime of the sheet. Implement
`frame()` and `handle(event)` from `fast_agent.ui.live.sheet_host.InteractiveSheet`.
Return a `SheetStep(done=True, result=...)` to finish. Cancellation returns `None`;
do not open another picker in that case. Import Live modules only on this path
if your plugin supports older hosts:

```python
run_sheet = getattr(ctx, "run_sheet", None)
if run_sheet is not None:
    from fast_agent.ui.live.sheet_host import ListItem, ListSheet

    choice = await run_sheet(
        ListSheet(title="Choose", items=[ListItem(key="one", label="One", value=1)])
    )
```

### Plugins with their own terminal UI

Starting with fast-agent 0.12, plugins supply their own terminal UI dependencies.
The `prompt-toolkit` extra has been removed. If you use Session Finder 0.5.0,
update to 0.6.0 or later rather than installing Prompt Toolkit:

```bash
fast-agent plugins update session-finder
```

Session Finder uses a native Live sheet in both views and returns text results
when sheets are unavailable. If your plugin needs a separate library for a
fallback picker, import it only inside that fallback.

Wrap both the **construction** and the **run** of an external picker in
`with ctx.terminal_interaction():`. The Live display owns
stdin and screen updates outside this block. Keep searches, network calls, and
result formatting outside it so the host stays responsive.

```python
from fast_agent.command_actions import PluginCommandActionResult, TerminalInteractionUnavailable

try:
    with ctx.terminal_interaction():
        choice = await MyPicker(items).run_async()
except TerminalInteractionUnavailable:
    return PluginCommandActionResult(markdown=summary)
```

Live handoff requires an interactive POSIX TTY. A Windows or headless Live
session can have `ctx.is_tui` set without
being able to open a picker. The same fallback works on ACP. Catch the specific
exception so errors in the picker itself are not mistaken for a missing terminal.

## Handler API

--8<-- "_generated/plugin_api.md"

## Card Packs

Card packs can reference command plugins by name in manifest schema v2:

```yaml
schema_version: 2
name: codex
kind: card
install:
  agent_cards:
    - agent-cards/dev.md
  files:
    - fast-agent.yaml
plugins:
  required:
    - edit-assistant
  recommended:
    - session-html
```

Required plugins are installed and enabled when the pack is installed.
Recommended plugins are discoverable metadata for users and future tooling.

Required plugins are resolved from the same marketplace that supplied the
selected card pack. This keeps private/custom registries self-contained:

```bash
fast-agent cards --registry ./my-packs.json add codex
```

If `./my-packs.json` contains the `codex` entry above, it should also contain a
matching `command_plugins` entry for `edit-assistant`. `fast-agent` will use
that registry for the pack's required plugins during install and update, even if
your normal plugin registry points somewhere else.

You can still keep a separate plugin registry for ad hoc plugin installs:

```yaml
plugins:
  marketplace_urls:
    - ./my-plugins.json
```

That registry is used by `fast-agent plugins add ...`. It is not the dependency
source of truth for a card pack installed from another registry. The simple rule
is: if a pack declares `plugins.required`, publish matching `command_plugins`
entries alongside that pack in the same marketplace file.
