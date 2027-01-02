---
title: Terminal reference
description: Inspect tool results, configure terminal rendering and troubleshoot Live sessions.
---

# Terminal reference

For a first session, start with [Using the TUI](../guides/tui.md).
For startup flags, see [fast-agent go](go_command.md#terminal-display).

## Working in Live

Press **?** at an empty prompt for shortcuts. **F3** or **Ctrl+x 3** cycles
the View Mode forward. **Shift+F3** cycles backwards.

| View Mode | What you see | Command |
| --- | --- | --- |
| **Clean** (default) | Related steps grouped into summaries, without completed-turn receipts. | `/view clean` |
| **Compact** | The same summaries, with a receipt after each turn. | `/view compact` |
| **Standard** | Individual steps and sandbox code, with long scripts shortened. | `/view standard` |
| **Detailed** | Expanded steps, including reasoning and previews of tool results. | `/view detailed` |

Changes apply to this session only. Set [`tui.detail`](config_file.md#terminal-display-settings)
to choose the starting mode. `/compact` still compacts conversation history.

In fullscreen, Live shows the newest answers first, then fills in older
turns above them. A page normally holds up to 40 turns or about 500 UI
widgets. Switching views doesn't trade those turns for script previews.
In Standard and Detailed, Live shows the newest script first and may leave
older scripts folded. Expand a step to inspect recorded code and results
without rerunning it. Folding it frees the display widgets.

When you scroll back, Live holds your place and signals new activity. Press
**End** or scroll to the bottom to catch up. To load another page, click
**Show earlier** at the top of the transcript or focus it and press **Enter**.
This only changes what Live displays, not the conversation sent to the model.

**F4** opens the inspector.
**F5** opens the harness sheet. **Ctrl+G** switches agents. Where supported, use **F6** for
reasoning effort, **F7** for verbosity, **F8** for web search and **F9** for web fetch.
On supported models, **F11** toggles [persistent reasoning](../models/providers/openai.md#persistent-reasoning)
and restores your previous effort when pressed again. If your terminal captures
**F11**, use **Ctrl+X** then **L**.

### Inspect the harness

Press **F5** (or **Ctrl+X** then **5**) in either Live view. Use **↑/↓** to
select a row, **Tab** to change tabs, **?** to show or hide details, and
**Esc** to close.

- **Capabilities** shows the active agent’s tools. Press **Space** to toggle
  subagents, harness tools or agent resource discovery independently. Changes
  take effect for this agent without editing configuration files. You can
  inspect settings during a turn, but wait for it to finish before changing tools.
- **Skills** under **Capabilities** shows local skills loaded by the agent,
  cached MCP skill counts and skill settings. Press **Enter** on this row or
  **s** from either tab to open `/skills`. **Esc** returns to the harness.
  Staging a skill instead adds it to the start of your draft and returns to the composer.
- **MCP Config** lists attached and detached servers. Press **c** to connect
  the selected server now without changing your draft. For OAuth, press **v**
  to check for a saved login in the OS keyring. Only **Signed in** confirms
  that the server accepted it. Press **a** to add an HTTP, npx or uvx
  entry, or **e** to edit its description. A saved entry defaults to its
  original **Project** or **Global** file. Choose **Session** for a temporary
  override. **Connection** defaults to **Keep**; select **Replace** to enter
  a new target.
  To [keep a connection](../mcp/client-servers.md#save-an-ad-hoc-connection),
  **Tab** to **Save to** and select **Project** or **Global**. **Auto-connect**
  is off by default. **Enter** reviews a file change and **Enter** again writes it.
  The optional **HTTP header** field accepts `${TOKEN}` for Bearer auth or
  `X-API-Key: ${KEY}`. For npx and uvx, use **Environment**, e.g. `API_KEY=${KEY}`.
  Files store the reference, not the value.
  **Session** edits need only one **Enter** and never write a file.
  Press **x** to remove a session entry or hide a file-backed one; **r** restores
  the last hidden entry. Disconnect before changing an attached server’s target.

In `/mcp`, **F5** or **Ctrl+X** then **5** opens
[MCP Config](../mcp/client-servers.md#manage-server-entries-in-live) for the
selected server. **Esc** returns to `/mcp` with updated connection status.
When no server is connected, **Enter** on a saved entry prepares `/connect <name>`
for review; **c** in `/mcp` opens a prompt for a different target.

On a Herdr coordinator, `herdr_delegate` can take the place of `subagent`
when you want an interactive worker you can follow up with. You can keep
`subagent` available for short, self-contained tasks.

### Choose or change a model

Run `fast-agent go --model` before a chat, or use `/model switch`
(**Ctrl+x** then **m**) to start a fresh conversation on a different model.
In the [picker](../models/index.md#model-picker-and-defaults), type to search
and press **Tab** to move between **Ready**, **My Models** and **Not ready**.
**Alt+A** or **Ctrl+L** changes catalog scope. **F3** now tunes the highlighted
model. Press **Esc** to clear a search, then **Esc** again to return.

To change a shared name such as `$system.fast`, open
[model references](../models/index.md#set-a-model-reference). For questions
from an MCP server, see [form controls and URL consent](../mcp/elicitations.md).

### Mention a model without switching chats

In the live composer, type `^m:sol` or `^model:sol` and choose a provider with
the arrow keys. **Tab** inserts the full model specification as editable text.
You can also type `use model sol` and press **Ctrl+Space** to complete `sol`,
or use **Ctrl+x** then **i** to open the [model picker](../models/index.md#model-picker-and-defaults)
with your filter intact. **F2** shows details, **F3** tunes the model and **F6**
cycles effort. Press **Enter** in the list to insert the previewed text. **Esc**
backs out of a form, clears the filter or closes the picker.
**Ctrl+x** then **m** opens the same picker to switch the current chat instead.

For a Herdr task, try `^delegate:sol` and press **Tab**. The result might be:

```text
Delegate to Herdr workers using codexresponses.gpt-6.2-sol?reasoning=high:
```

Check the provider and access label before inserting: the same model can appear
under a plan and a metered API key. The suggestions use local credential status,
not a live check of access or quota. Recent inserts stay in this session,
separate from recent startup and switch choices in your fast-agent home.
Inserting text doesn't start a worker or enforce a billing route at dispatch.

### Mention or visit a Herdr terminal

Inside [Herdr](../guides/herdr.md), type `^h:` or `^herdr:` anywhere in a live
prompt. Filter by address, worker name, agent, space or tab, folder, or conversation
title. For example, type `Ask ^h:review`, select a row with the arrow keys and
press **Tab** to get `Ask t27`. Remote addresses keep their machine prefix,
such as `build/t27`.

While a terminal is selected:

- **Tab** or **Enter** inserts only its address. It doesn't send a message.
- **Ctrl+P** peeks at the terminal over your tab.
- **Ctrl+G** focuses its pane, or peeks if it's a background worker without a pane.
- **Esc** closes the menu. Navigation leaves the draft and cursor untouched.

The list comes from `hc` and includes other live terminals, not saved chat history.
Peek and Go to need a running Herdr window. If `herdr-app` isn't on your PATH,
set `FAST_AGENT_HERDR_APP` to its executable path. In Herdr you can also
Ctrl-click a live address (Cmd-click on macOS) to peek.

If you're viewing this terminal from another computer, set
`FAST_AGENT_HERDR_APP_MACHINE` to its name from `hc machine ls` before starting
fast-agent. For example, `FAST_AGENT_HERDR_APP_MACHINE=laptop fast-agent go`
routes **Ctrl+P** and **Ctrl+G** to the app on `laptop`. Both cores must know
each other, and `herdr-app` must be on the viewer's PATH. The menu still inserts
addresses for the machine running fast-agent. Native Ctrl-click uses the viewer's
machine names, so use the keyboard shortcuts when those names differ.

### Copying from detail panes

In fullscreen mode, drag across text in a read-only detail pane or the **F4**
inspector. Releasing the mouse copies just the selected text, without the
surrounding list or controls. This also works in file previews, prompt history
and tool approval dialogs. Copying does not approve a tool call.

Where offered, **Ctrl+Y** copies the item named in the shortcut bar, not the
selection. For example, in `/tools` it copies the full definition, and in the
`/skills` reader it copies the path or URI. Sign-in prompts keep their explicit
**Copy link** action.

### Opening links and signing in

fast-agent publishes terminal hyperlinks (OSC 8). **Your terminal opens the link**, not
the process running fast-agent. In Herdr desktop, use **Ctrl-click** on Linux or Windows,
or **Cmd-click** on macOS. Other terminals and touch clients have their own gestures.
A plain click in the transcript doesn't launch a browser on the agent's machine.

In Discovery, OAuth and URL consent prompts, use **Ctrl+Y** or the **Copy link** control
when offered to copy the destination instead. Only copy authorization links to a trusted
clipboard. Following or copying a link doesn't submit a response. For a URL consent
request, review the destination, then explicitly confirm or decline. If asked for an
OAuth callback, paste the complete redirect URL into the callback prompt, not the chat.

`fast-agent auth provider login` defaults to device codes for Codex, GitHub Copilot and
xAI. Visit the verification page on your device and enter the displayed code. MCP
servers may instead require browser authorization with a redirect. When the browser
and agent are on different machines, `localhost` in the browser refers to the
browser's machine; use the callback paste option if provided.

## Live inference and cost

In an interactive Live session, press **F4** and then **1** for
Inference. The first line shows the current request’s elapsed time and time to
first token (TTFT). Between requests it shows the last completed request.
Each completed call updates the token counts, cache usage and cost, even if
the agent is still running tools. Counts are not estimated from streamed text.

Requests appear newest first, grouped by turn with a subtotal. Use **[** and
**]** to step to an older or newer turn, or **Home** to follow the latest.
Press **2** for Cost, **3** for Tasks & Queue, **4** for Agents or **5** for MCP & PTC.

**MCP & PTC** shows the active agent’s attached MCP servers and the keys it has
saved with `store()`. A **tool call** is an MCP `tools/call`. The larger **ops**
count includes all MCP operations, including negotiation and catalog discovery
(`tools/list`, `resources/list`, etc.). `/mcp` → **activity** breaks these down
by method. The channel timeline counts transport messages, not operations: a
cached listing can count as an operation without sending an HTTP request.
For HTTP POST JSON, `resp` counts JSON-RPC replies, including errors. A dash
means unavailable or unmeasured, for example on SSE streams.

When an agent saves a [Python helper](../guides/ptc.md#inspecting-session-helpers),
**F4 → 5** also shows its signature, revision and author model when known.
Native helpers show total calls and the number of later cells that used the
revision. Stored helpers show the key and checked reloads, not calls.
Use `/helpers` to open the interactive helpers sheet (or jump there with
`ctrl+o` from `/tools` when helpers exist), `/helpers list` for a transcript
listing, `/helpers show <name>` for syntax-highlighted source, `/helpers log`
for activity, and `/helpers diff <name>` to compare revisions. [Local resume](../guides/ptc.md#resuming-a-saved-helper)
keeps the current native revisions and call counts, not earlier diffs or events.
**Restored · source only** identifies a stored literal, not a callable helper.

The Cost tab shows the active agent’s session total, including its workers
and subagents. Turns appear newest first. When a turn finishes, its total
includes the main agent, each named `hc` worker and in-process subagents
grouped together. Indented rows break down that total; don't add them again.
Workers that span turns contribute only their new calls to each turn.

Resuming a session restores the saved breakdown. Older sessions and
compacted histories may lack per-turn attribution. In that case, the
**Worker totals** section shows worker and subagent usage for the whole
session. Those costs are already included in the session total. If a worker
ledger goes missing or shrinks, the total retains the costs already recorded
on that worker’s turn receipts.

For local `hc` workers, the row names the harness and worker, for example
`fast-agent · review`, `Claude · tests` or `Codex · build`. In a saved Live
session, fast-agent can also meter `claude` and `codex` launched directly
by `hc` without wrappers or hooks. It matches Claude Code’s PID file or
Codex’s open rollout file (`/proc` on Linux, system `lsof` on macOS), then
reads usage records from that session’s local transcript. Only the worker
identity and usage are saved with the parent, not the transcript.

The agent running the turn owns the worker, even if you switch agents
before the worker starts responding. `pending` means the worker is still
busy and has no new calls to show. `unavailable` means a matched session
didn't report readable usage.

CLI metering is best effort:

- Only the main Claude Code or Codex session is followed. Subagents that
  these CLIs run in separate transcripts aren't included.
- Overlapping launches of the same CLI session share one meter. If they
  belong to different agents or parent sessions, fast-agent skips ambiguous
  calls rather than guessing who made them.
- A shared Codex daemon, disabled history, or a very short run can prevent
  matching. Use `codex --no-daemon` for a dedicated local Codex process.
- When Live exits or loses its Herdr connection, it tries one last read.
  Saved usage survives a restart, but monitoring doesn't resume for workers
  that were already running.

Set `FAST_AGENT_DISABLE_NATIVE_USAGE=1` before starting fast-agent to
disable this discovery.

Pricing works offline without a plugin. Fast-agent uses positive costs
reported by the provider or looks up rates in its bundled pricing catalog.
`≈` marks a list-price estimate for a subscription, not a bill.
Calls with no known price show `unpriced`; `≥` means the total covers
only the priced calls.

Use **PgUp/PgDn** to scroll and **F4** or **Esc** to close the inspector.
In scrollback mode, editing the draft leaves the inspector visible but returns
navigation keys to the composer. Close and reopen it with **F4** to use its
shortcuts again.

## Tool calls and results

### Inspect sandbox calls in fullscreen

Press **Shift+↑** to focus the latest visible response or tool block.
On an assistant response, press **c** to copy the whole message as Markdown,
including fenced code. Use **↑** or **Tab** to move to older blocks, **↓** or
**Shift+Tab** for newer ones, and **Esc** to return to your draft.

To inspect a tool group, move to it with **↑** and press **Enter** to open it.
Select a sandbox step with the arrow keys, then press **Enter** to expand it. Each tool call has a
number in the order it started. Use **↓** to focus a call with a result, then
**Enter** to open it. You can open several results at once in the same
list. **←** folds the current result; press it again to return to the sandbox.

For large batches, **Detailed** initially shows the first 40 calls. Press
**Enter** on the sandbox or click **more calls** to show the rest. The
**/copy** picker includes all retained results even before you expand the list.

Printed output has its own **stdout** row after the calls. Use **↓** to
select it, **Enter** to open or fold it and **c** to copy just the printed
text. Opening a numbered call does not toggle stdout.

Expanded JSON objects and arrays are indented and syntax highlighted. Set
`NO_COLOR=1` to keep the indentation without colour. Incomplete JSON and very
large or deeply nested documents fall back to plain text. Copy shortcuts use
the original retained text, not the formatting shown on screen.

On a call, **c** copies that call’s full retained text, even when the display
omits lines. On the sandbox, **c** copies the script, **o** copies printed
output and **r** copies the return value. The copy picker lists these separately.
When you resume a saved fullscreen session, you can reopen and copy nested
results without running the tools again. Older sessions, hidden results and
calls with no retained text show the call without an expansion arrow.

Local session JSON can contain tool output you never printed or returned.
Treat it as private. The session saves complete child text only, up to 262,144
characters per sandbox and 2,097,152 across the history, favouring newer
messages. A result that does not fit is skipped, not shortened. These copies
are separate from model messages and are omitted from ordinary conversation
and trace exports. Text explicitly printed or returned remains part of the
conversation.

In **Detailed**, long results start with a preview. Press **Enter** or **→** to
expand a clipped result, or click the sandbox result label or standalone tool
header. **←** folds the step directly. For printed output, use **s** or click
the `stdout` label to expand a preview or toggle the output independently.
When the expanded view still omits text, use the copy shortcut shown on the
focused row. On a standalone tool, **c** copies its result or patch.

A **tool search** row reports what `search_tools()` found, not what ran.
For example, `2 of 4 matches` means the search returned two matches out of
four. Open the sandbox step to see up to four sources with their individual
counts and top match. Open the numbered search to inspect or copy the actual
response. `Already shown` counts definitions seen earlier in that same script.

### Read sandbox calls in live scrollback

In **Clean** and **Compact**, related steps share a summary. In **Standard** and **Detailed**,
each sandbox call gets a number in start order, even when calls finish out of
order. A tool search lists the sources it found. A call’s short response
appears on its row. **stdout** is what the script printed; **result** is what
it returned. Both appear if the script did both.

**Detailed** shows formatted JSON and previews up to 40 lines or 2,400
characters of printed output, return values and successful standalone tool
results. Use **`/copy`** to choose the original retained text, including
individual numbered responses. Use **Ctrl+O** for fullscreen navigation.
Changing View Mode with **F3** doesn’t rewrite lines already in scrollback.

### Compact tool activity

In the compact transcript, sandbox `search_tools()` shows the query first,
with results indented below. Each shown source gets a row with its match
count and top tool. Recognized JSON tool results can show a short preview,
such as a returned item count and up to two names. Other results keep the
ordinary summary. These previews only affect
scrollback, not the tool data the model receives.

Individual generic programmatic calls show the tool, timing and known result
count on the header. Arguments use an amber `in:` row, result previews a cyan
`out:` row, and error details a red `err:` row. Compact PTC activity uses at most
96 columns; width clips a row without moving details into another row.
Successful serial reads of the same resolved tool in one cell can use a short
`in: Δ` row for changed arguments. The comparison is with the previous
successful, non-overlapping call to that tool, even if other tools ran between
them. Opaque strings show their length, for example `cursor=<10 chars>`,
without revealing the value. `Δ cursor=<10 chars> (changed)` means the input
differs, even if its length stayed the same. It does not say where the cursor
came from, whether it advanced, or whether more results are available. Failed and cancelled calls keep their own
argument summary. An overlapping burst can show identical arguments once if
the tool declares itself read-only. A call that hasn't
finished after about 600 ms gets a `running…` line first; a slow batch shows
how many calls are still running. The completion is printed separately rather
than rewriting scrollback. In the live progress panel, concurrent MCP calls
from the same sandbox cell share one row.

In compact PTC output, the built-in `events()` tool leads with the outcome
(for example, `Subscribed to playground/system.pulse`) instead of separate
`in:` and `out:` rows. Discovery and status show up to three entries in a tree,
followed by a count of any remaining entries. If a call is slow, the initial
activity line and its completion share the same call ID. Full detail and sandbox
return values are unchanged.

In compact PTC output, overlapping foreground shell calls that exit with
code 0 and run for under about 600 ms share one summary line, such as
`7× bash · exited 0`. Time waiting to launch does not count toward that limit.
At 600 ms, a group with pending calls shows how many are still running out
of the total so far. If exactly one call is pending, its ID links the running
line to its individual result. Non-zero exits keep their individual inverse exit-code
badges, and slow calls and process handles still appear individually.
This does not change direct shell calls or the results passed to the sandbox.
Set `logger.tool_display.aggregate_parallel: false` to keep individual rows.

Set `logger.tool_display.arguments` or `logger.tool_display.results` to `all`
to opt into detailed arguments or results, or use `logger.tool_display.layout:
full` for the full tool cards.

### File previews

When the internal `read_text_file` tool is used, by default 5 lines of the file are displayed. Adjust this with `shell_execution.output_display_lines`, `SHELL_EXECUTION__OUTPUT_DISPLAY_LINES`, or `fast-agent config shell`.

Use `/history detail <turn>` to review the full contents of a specific turn and its tool calls.
When a stored MCP result includes `structuredContent`, its JSON is shown alongside the result's
content blocks.

### Output review

By default, **`fast-agent`** truncates tool inputs and outputs.

Use `/history review` to review the latest turn in full, or `/history review <turn>` to select a
specific turn.

A turn starts with a prompt you typed. Messages delivered by herdr-core (`hc send`, child exit
notices) continue that turn rather than starting a new one, and are shown under an `hc · …`
heading. `/history rewind` and the `/history` turn table count turns the same way.

## Inspecting tool schemas

Open `/tools`, then use **↑** and **↓** to preview a tool without running it.
To see its full input schema and any declared output schema, press **Esc**
and run `/tools <name>`.

For example, after [connecting Hugging Face as `hf`](../guides/tui.md#inspect-an-mcp-call),
try `/tools hf__hf_whoami`. **Page Up** shows the two schemas together.
The recording uses a local example server.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Terminal recording: browse tools and inspect a profile schema"
  data-fa-asciinema-autoplay="false"
  data-fa-asciinema-cast="../../assets/tui/mcp-tool-schema.cast"
  data-fa-asciinema-cols="88"
  data-fa-asciinema-rows="28"
  data-fa-asciinema-poster="npt:0:10.7"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="3"
  data-fa-asciinema-fit="width"
>
  <div class="fa-terminal-theme-switch" aria-label="Terminal theme">
    <button type="button" data-fa-terminal-theme="auto">Auto</button>
    <button type="button" data-fa-terminal-theme="light">Light</button>
    <button type="button" data-fa-terminal-theme="dark">Dark</button>
  </div>
  <div data-fa-asciinema-target></div>
</div>

<!--
Cast asset:
- Source: docs/docs/assets/tui/mcp-tool-schema.cast
- Regenerate: uv run scripts/docs.py cast-build mcp-tool-schema
- Replay locally: asciinema play docs/docs/assets/tui/mcp-tool-schema.cast
-->

### Select tool definitions

With [programmatic tool calling](config_file.md#programmatic-tool-calling-ptc)
enabled, open `/tools select`. **Space** checks a function. **Enter** adds
the selected `^tool:` mentions to your draft.
[Watch the steps](../guides/tui.md#choose-tools-for-a-prompt).

![Two checked Hugging Face functions: dataset rows is already in context at +0; dataset structure would add 702 tokens](../assets/readme/ptc-tool-select.png)

Both functions are checked, but only **dataset structure** adds tokens.
The model already has the definition for **dataset rows**.

| Mark | What it tells you |
| --- | --- |
| `☑` / `☐` | Whether you've selected the definition for the next message. |
| `●` / `○` | Whether the model already has the current definition in context. |
| `+702` | Estimated extra tokens for the definition, not the cost of running the tool. |
| `×1` | One call in retained history, including calls from inside `exec_sandbox`. |
| `changed` | The model has an older definition. It gets the update on the next step. |

Checking a box doesn't fill the dot. The model gets the definition when you
send the mention or when `search_tools()` returns it.

In `/tools`, use **Tab** or **Shift+Tab** to browse **Called** (tools that ran
in retained history) and **In context** (functions whose current definitions
the model has). These tabs appear when they have matches.

Press **Ctrl+F** to cycle **All → In context → Not shown → Called**.
This works alongside text search within each tab. For example, choose **Called**
and filter by **Not shown** to find functions that ran but whose definitions
aren't in context now. To inspect a single server, use
[the Tools tab in `/mcp`](../mcp/client-servers.md#inspect-tools-by-server).

### What the model receives

- **API** lists tools sent with the request, including `exec_sandbox`.
- **Upfront** lists Python functions described in `exec_sandbox`. Use
  `/tools ptc` to read the exact description.
- **Searchable** functions can be called by name even without a definition
  in context. That's how a tool can show both `×1` and `○`.

Only the tool that ran gets a call count. Searching for `hf_job_run` and then
running `hf jobs run` via `shell()` counts as a search and a shell call,
not an MCP tool call.

### Inspect the tool cache

`catalog 15m` shows the age of the local catalog snapshot, not a guarantee
that the next listing is cached.
The `stale` badge means the catalog has expired or been invalidated, not that
a previous call reported a stale definition.

Open **`/mcp cache`** or select a server in `/mcp` and tab to **Cache**.
Use **[** and **]** to switch servers. Opening the tab reads local state only.
It shows the [effective policy](../mcp/client-servers.md#tool-catalog-reuse),
catalog age and lifetime, disk entry, reuse counts and tag activity.

**Model context** counts reachable tools. **Current** means the model has the
current definition, **changed** means it has an older one, and **unseen** means
the definition hasn't been disclosed in the retained conversation. **Upfront**
tools are included automatically rather than loaded on demand.

| Key in Cache | Action for the selected server |
|---|---|
| **Ctrl+R** | Fetch a fresh catalog. In Connection and Activity this only refreshes status. |
| **Ctrl+D** | Clear the disk entry without changing the active catalog or model context. |
| **m** | Choose **t** (TTL), **o** (optimistic), or **b** (bypass). **Esc** cancels. |

During a turn, you can inspect the cache but not change it.

## Shell integration

Start with `fast-agent go --shell` to enable the local shell. You can run a shell command with `!` - for example `! git status`. When the active agent uses a local shell environment, commands run attached to your terminal, so interactive programs such as `! nano` work as expected. If the active agent uses a remote or sandbox environment, `!` runs in that environment; use `!!` to force a local shell command instead.

Use `!!!` to run a command in the active agent environment and insert its output into the next prompt, where you can edit it before sending.

You can enter an interactive shell by typing `!` ++return++ (`!!` ++return++ for a local shell). Child shells get `FAST_AGENT_SHELL_CHILD=1`. Type `exit` to return to `fast-agent`.

File names and paths can be automatically completed with either ++tab++ or ++ctrl+space++.

### Durable background processes

Persistent local background commands are supervised independently of the
fast-agent invocation that started them. On POSIX systems with fast-agent home
enabled, their records and output are stored under
`.fast-agent/processes/` (or the configured fast-agent home).

Use:

```text
/process
/process --history
/process attach <process-id>
/process terminate <process-id>
```

`/process` shows processes already managed by the current runtime and durable
processes discovered from earlier invocations. `attach` adopts management and
output observation in the current runtime; it does not reconnect terminal
input. Once attached, the model-facing `process` tool can inspect output, wait,
or request that the supervisor stop the process.

`terminate` stops a process already managed by the current runtime or sends a
stop request to a discoverable durable process without attaching it. Durable
termination remains supervisor-mediated; unavailable records are never
signalled directly.

The session active when a process starts is recorded as provenance. Attaching
from another session adds a non-owning association: deleting, forking, or
leaving a session does not stop the process. Startup reports available durable
processes and identifies their associated sessions when those sessions still
exist. Resuming a session reattaches its active durable processes and warns
about associated unavailable records. Discovery marks records unavailable once
both the supervisor and child process have disappeared, or when a stale launch
never published either process ID. Their provenance and retained output remain
in history until normal terminal-record retention removes them.

Durable supervision is currently local and POSIX-only. Session-scoped commands,
remote execution environments, Windows, and `--no-home` retain their existing
process lifecycle behavior.

Fast-agent retains the newest 100 completed durable process records and
automatically removes older terminal records. Active records are not removed by
retention cleanup. Each stdout, stderr, and combined durable output log is
capped by `shell_execution.durable_output_max_bytes`; output beyond the cap is
still drained but is reported as dropped and is unavailable for later readback.
If the process store cannot be created or fails its private-directory checks,
fast-agent logs a warning and continues with ordinary shell execution while
durable management is disabled.

## Images and documents

### Paste and attach

You can attach images and documents using `/attach` or by using the `^<uri|file>` syntax. The indicator in the status bar shows a count of attachments, and is green if they are found, red if there is an error. Press ++f10++ to clear all attachments.

You can paste images directly with ++alt+v++. In terminals that reserve that chord, ++ctrl+alt+v++ is also bound.

In Herdr app, **Ctrl+V** in a terminal on another machine uploads a clipboard image
to that machine and pastes its path. fast-agent recognizes a paste containing only
existing absolute image paths and adds attachments automatically when the model
supports images. When it does not, the path is inserted as text with a hint to
switch models with `/model`; submitting a file path on its own explains how to
`/attach` it instead of reporting an unknown command.
This also works in Herdr-managed remote terminals: run an updated fast-agent on
the remote machine. Ordinary text pastes and paths inside slash/shell commands
remain unchanged. Alt+V / Ctrl+Alt+V instead reads the clipboard on the machine
running fast-agent; it does not forward your desktop clipboard over SSH.

Automatic image rendering supports Herdr's Kitty graphics, including terminals
that return their graphics capability reply after their general terminal reply.
`logger.terminal_images.backend: kitty` remains an explicit override; `halfcell`
opts into lower-resolution character-cell graphics.

Local image attachments, including pasted clipboard images, are displayed inline after your message when terminal image rendering is enabled. Remote image URLs remain as links.

### Image viewer

Images received from the Assistant or tool calls are rendered to the console on the final turn. Local images that you attach to a user message are previewed in the user panel beneath the attachment link text.

In Live, this demo streams progress from an MCP image tool and renders the
returned landscape inline. It then opens `/mcp` to inspect the connection.
A local MCP fixture and scripted model replay a Z-Image Turbo sample from an
earlier demo; no Hugging Face account or live image generation is involved.

!!! note "Recording format"
    The recording uses half-cell rendering so asciinema can capture the image
    as ordinary terminal cells. In a compatible terminal, fast-agent can use
    higher-resolution image protocols instead.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Live renders a sunrise over an alpine lake, returned by an MCP image tool"
  data-fa-asciinema-cast="../../assets/tui/hf-image-generation.cast"
  data-fa-asciinema-cols="106"
  data-fa-asciinema-rows="32"
  data-fa-asciinema-poster="npt:0:09.7"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="2.5"
  data-fa-asciinema-fit="width"
>
  <div class="fa-terminal-theme-switch" aria-label="Terminal theme">
    <button type="button" data-fa-terminal-theme="auto">Auto</button>
    <button type="button" data-fa-terminal-theme="light">Light</button>
    <button type="button" data-fa-terminal-theme="dark">Dark</button>
  </div>
  <div data-fa-asciinema-target></div>
</div>

<!--
Cast asset:
- Source: docs/docs/assets/tui/hf-image-generation.cast
- Regenerate: uv run scripts/docs.py cast-build hf-image-generation
- Replay locally: asciinema play docs/docs/assets/tui/hf-image-generation.cast
-->

### Terminal images

Image rendering automatically uses reported terminal graphics support, including
Kitty graphics inside Herdr. Herdr can report Kitty support even when the outer
terminal cannot display it. For Herdr inside Foot or Windows Terminal, select
half-cell rendering:

```yaml
logger:
  terminal_images:
    backend: halfcell
```

Alternatively, select it for a terminal environment:

```bash
export LOGGER__TERMINAL_IMAGES__BACKEND=halfcell
```

In PowerShell:

```powershell
$env:LOGGER__TERMINAL_IMAGES__BACKEND = "halfcell"
```

Explicit configuration takes precedence over this environment variable; leave
`backend` unset in YAML to select it via the environment. Restart fast-agent
after changing these settings. With Herdr inside Ghostty or Kitty, leave the
backend at its automatic default or explicitly select `kitty`.

## Terminal integration diagnostics

```bash
fast-agent check terminal           # Probe capabilities on an interactive terminal
fast-agent check terminal --image   # Also draw a portable resolution test chart
fast-agent check terminal --json    # Scriptable report; no terminal probes or graphics
```

The check reports TTY availability, configured image backend, the actual selected
renderer, reported Kitty/Sixel support, cell-pixel geometry, Herdr core terminal ID
when supplied, and eligibility for OSC 7501 status reporting. `TERM_PROGRAM` is
shown only as a hint, not treated as proof of capabilities. A cell size can be a
library fallback if the terminal supplies none.

`--image` uses the configured renderer and a viewport-fitted chart of small text,
fine stripes and a gradient, without system font dependencies. It requires an
interactive terminal and cannot be combined with `--json`. Images are not drawn
by default. No model calls, clipboard access, uploads or lifecycle status writes
are performed; model vision support is explicitly left unchecked. In redirected
output and JSON mode, active graphics probing is skipped and unknown fields are null.

## Terminal program status (OSC 7501)

Interactive fast-agent sessions emit the
[Program Status Protocol (OSC 7501)](https://www.superlogical.com/rex/docs/build/program-status)
by default. Supporting terminals and managers, including herdr-core and the new
Herdr app, can show when fast-agent is idle, working, or waiting for human input.
The report includes a session title, context usage, model and the active agent's
running cost. In saved sessions, each fast-agent worker updates its own cost
as it makes model calls, even during its first turn. It uses the same pricing
catalog as [F4 → Cost](#live-inference-and-cost). `≈` marks a list-price
estimate, not a bill. If any call can't be priced, the report shows token
counts instead of an incomplete total.

A plugin can replace the cost line after a turn, for example with
`$turn ($session)`. The next model call updates the running cost again.
Metadata changes retain the current state; exiting clears the report.

For example, when the live terminal waits for [MCP sign-in](../mcp/mcp-oauth.md),
it reports `state=blocked:app=fast-agent:kind=auth`. Herdr can show **Needs you**
even before the first prompt or in the middle of a tool call. The status does
not include the device code or approval URL.

This is independent of OSC 133 scrollback markers and `logger.enable_prompt_marks`.
No Herdr installation, environment detection, or capability query is required.
Unsupported terminals normally ignore these sequences; multiplexers such as tmux
may discard them rather than forward them.

To disable OSC 7501 output, set this environment variable before starting fast-agent:

```bash
export FAST_AGENT_DISABLE_PROGRAM_STATUS=1
```

In PowerShell:

```powershell
$env:FAST_AGENT_DISABLE_PROGRAM_STATUS = "1"
```

Values `1`, `true`, `yes`, and `on` disable reporting (case-insensitive). There is
no YAML setting. The opt-out does not disable OSC 133 or the legacy Herdr TUI's
socket integration.

Status output is restricted to interactive prompt sessions with terminal stdout;
it is skipped for redirected output and `TERM=dumb`. ACP/MCP protocol sessions
do not activate it. Raw terminal recordings may retain the reports, including
session titles derived from prompts; base64 encoding is not encryption.

The new Herdr app recognizes agents from their status reports. Displaying the
usage summary in its agents panel requires a custom mod reading the terminal's
`report.msg`; the old Herdr TUI's `$context`/`$cost` row configuration does not
carry over.

### Agent lifecycle status

Interactive fast-agent reports OSC 7501 status to compatible terminals, including
herdr-core. A turn or direct shell command starts as `working`. Human elicitation
uses `blocked` (`kind=question`; OAuth callback pastes use `kind=auth`) and restores
the previous state when it ends. Successful completion reports `idle`; Herdr decides
whether to show its unseen-completion `done` indicator.

Questions asked before the first prompt (the one-time recommended-plugins offer,
the startup model picker, and missing shell directory creation) also report
`blocked`, so an agent started with `hc run` shows that it is waiting for a person
instead of reporting no status. Once answered, the record is withdrawn until the
prompt reports `idle`.

Uncaught turn failures, exhausted-retry system errors, assistant `ERROR`/`TIMEOUT`
stop reasons, and nonzero direct-shell exits report `error`. The error remains while
waiting at the next prompt, including metadata/cost refreshes, and the next operation
clears it. Ctrl+C and task cancellation return to `idle`; conventional interrupt or
termination statuses (130, 143, -2 and -15) are treated as cancellation. A failed
individual tool call does not fail an agent turn that continues running. Token/iteration
limits and safety stops are not automatically classified as execution errors.

`hc wait` returns on either failure or completion; inspect its `status` rather than
assuming a returned wait means success. The old Herdr socket protocol has no error
state and retains its previous idle behavior; the richer status travels over OSC 7501.

### What an idle session is waiting on

Inside herdr-core, an idle fast-agent that will be woken by a child looks the same as a
finished one. When a turn ends, fast-agent asks hc for this terminal's unfinished children
and prints what it is still attached to:

```text
hc: 2 running - probe-a (t134), probe-b (t135) · will resume when they report or exit · 1 service running
1 background process still running; nothing will resume this session when it ends
```

- **Will resume**: child agents hc still counts as working, and child programs whose exit
  hc announces (started without `--no-notify`).
- **Services**: children started with `--label role=service`, such as dashboards and
  servers. They are counted, not listed, and are not expected to end.
- **Will not resume**: fast-agent's own `run_in_background` shell processes. Nothing wakes
  the session when they end; use `hc run --bg` for work the agent must come back to.

The same summary appears in the prompt toolbar (`hc: waiting on 2: probe-a, probe-b`) and
leads the OSC 7501 status message, so a terminal manager can show it. Outside herdr-core
nothing is read or printed.

Messages delivered by hc are shown under their own heading (`hc · t135 exited`,
`hc · t7 review`) rather than as text typed by a person.

## Terminal program resume (OSC 7577)

When a supporting terminal (such as Rex or Herdr) supplies `OSC7577_TOKEN` in
the environment, interactive fast-agent sessions emit the
[Program Resume Protocol (OSC 7577)](https://www.superlogical.com/rex/docs/build/program-resume)
so the terminal can automatically restore the session with
`fast-agent go --resume <session-id>` after a terminal restart or machine
reboot.

- `OSC7577_TOKEN` is removed from the process environment at startup so shell
  tools, MCP servers, and child processes cannot inherit or spoof it.
- The resume command is published once the active session has persisted
  history, updated when switching or forking sessions, re-emitted on `SIGCONT`
  after `Ctrl+Z`, and cleared on intentional exit (`STOP`, `EXIT`, `Ctrl+D`, or
  double `Ctrl+C`). Exiting due to terminal close, `SIGHUP`, or `SIGTERM`
  leaves the record intact so the terminal can restore it.
- For `local` and `--model-url`, the terminal command uses the session's saved
  model and omits the original endpoint URL. Runs with `--model-auth`,
  `--model-api-key-env` or `--auth` don't publish a resume command. The
  same applies when the endpoint used credentials from the environment or
  configuration automatically, or an older session needs an explicit URL.
  [Resume a private endpoint manually](../models/providers/custom-endpoints.md#resume-a-session).
- To disable OSC 7577 reporting while still stripping `OSC7577_TOKEN` from
  child environments, set `FAST_AGENT_DISABLE_PROGRAM_RESUME=1`.

## Messages and Herdr

Use [`/warm [minutes|off|status|ping]`](../guides/cache_warming.md) to keep the
prompt cache warm while idle or check recent keep-warm requests.

### Typing ahead and messages sent while working

In both Live modes, you can keep typing while a turn is running. Submitted text
is queued in arrival order. The active prompt mode determines how you submit it.
Enter submits and Ctrl+J inserts a newline in normal mode. In multiline mode
(Ctrl+T), Ctrl+J submits and Enter inserts a newline. Shift+Enter, Alt+Enter
(Option+Enter on Mac) and Ctrl+M insert a newline in either mode when the
terminal reports them distinctly. A plain carriage return always acts like
Enter, even if you pressed Ctrl+M.

Plain messages are consumed at the next tool-loop continuation, after the
complete tool batch and before the next model call.
This lets the agent read a worker report after `hc wait` returns, without first
finishing its answer. Consumed messages remain part of the current conversation
turn and are not replayed into the next prompt.

Shell commands (`!`, `!!`, `!!!`) wait until the turn ends and then run through the
normal shell path. Read-only slash commands
such as `/usage` can run during the turn. Other deferred commands, resource or
attachment mentions, and pasted image paths stay on the normal prompt path.
Later messages cannot overtake deferred input. Text without the active submit key remains a draft. Messages
arriving after the last continuation boundary become the next turn; `hc wait` returning
`reason: message` does not guarantee that all message bytes have arrived yet.

hc pastes behind whatever is already on the input line. A paste that starts with
`<hc` is submitted on its own, during a turn and at the idle prompt; the unfinished
draft stays in the input line. hc messages are never held back as commands.

`hc send` pastes text and presses Enter, so it assumes normal input mode. With
multiline mode enabled, its message remains a draft. Multiline message content
still works in normal mode through paste or Ctrl+J newlines followed by Enter.

The composer shows your draft and queued messages. Press ++up++ with an empty
draft to edit the last queued message. The OSC 7501 status reports the queued
count and stays busy while submitted input is waiting for the next turn.
An unfinished draft does not keep the session busy. Consumed messages appear
before the next model response.

Press ++escape++ (or Ctrl+C) to cancel the current turn; `hc interrupt` sends
Escape. Messages already queued are still sent after the cancellation. Forms such as
elicitation receive input normally while they are open.

With `--quiet`, a dumb terminal, or piped input, fast-agent reads one line
at a time between turns. Input waits for the current turn to finish.

During a terminal's first 10 seconds, `hc 0.1.17` requires 800 ms of quiet output
before sending, waiting at most 5 seconds per attempt. Continuous progress redraws
can therefore cause “still starting: its output has not settled” even after the
agent has accepted an earlier turn. This startup check happens before input reaches
fast-agent and is bypassed once the terminal is 10 seconds old; it is not a
restriction on established sessions. `--quiet` skips the Live redraws.
See [hc's startup check](https://github.com/herdrdev/herdr-core/blob/v0.1.17/crates/herdr-core/src/input.rs#L215-L246).

The opt-in real-terminal regression suite covers this separately from input queueing:

```bash
FAST_AGENT_TEST_HC=1 uv run pytest tests/integration/ui/test_hc_queued_input.py -v -rx
```

### Starting fast-agent with `hc`

See [Working with Herdr](../guides/herdr.md) for templates, the wake loop, cross-machine workflows, and built-in integrations.

fast-agent does not take its first message as a positional argument
(`hc run --bg fast-agent "task"` fails with an explanation). Either start it and
send the task once it reports `idle`:

```bash
hc run --bg --name helper -- fast-agent go
hc wait helper
hc send helper "Review src/x.py and report with hc send $HC_TERMINAL_ID"
```

or use an `hc` template (`~/.config/herdr-core/templates/<name>.md`) whose
`command` starts fast-agent; `hc` waits for `idle` and sends the template body plus
your task as the first message:

```markdown
---
name: fa-reviewer
description: fast-agent code reviewer
command: fast-agent go --model sonnet
---
Review the requested files. Read-only.
```

`hc run` starts programs with herdr-core's environment, not your shell's: use an
absolute path to run a development or virtual-environment build.

## Colours, Markdown streaming and scrollback

**`fast-agent`** streams reasoning, assistant responses and tool calls to the console, rendering markdown while protecting the scrollback buffer.

ANSI colours are used throughout to match your existing preferences. OSC133 and prominent `final response` markers are used to assist scrollback navigation.

The `apply_patch` tool (supplied, and exposed by default to Codex and `GPT-5.2`+ models when shell file-edit tools are enabled) has highlighting applied during streaming.

Tools can be labelled as generating python code for syntax highlighting (especially useful when integrating with [Pydantic Monty](https://github.com/pydantic/monty))

Shell tool previews also highlight recognized heredoc bodies using the language
of the stdin interpreter. This includes direct interpreters such as
`python -`, repository-standard wrappers such as `uv run python -`, and
TypeScript executed with `pnpm exec tsx -` (including `pnpm -C <dir> exec`).
Highlighting is applied while the heredoc is still streaming.

## Markdown theming

Markdown element colours are themeable with `logger.theme_file`; fenced-code rendering uses `logger.code_theme`.

The default Rich theme is equivalent to:

```ini title="fast-agent-theme.ini"
[styles]
markdown.h1 = bold yellow underline
markdown.h2 = yellow underline
markdown.h3 = bold yellow
markdown.h4 = italic yellow
markdown.h5 = italic yellow
markdown.h6 = dim yellow

markdown.link = bright_blue underline
markdown.link_url = bright_blue underline

markdown.code = bright_green on black
markdown.block_quote = blue

markdown.table.border = bold dim white
markdown.table.header = bright_yellow
markdown.hr = yellow dim
```

Save a modified copy and point `logger.theme_file` at it to override these styles.

## Changing settings

Open a settings form from the shell. **Tab** moves between fields. Check the
description below the list, then press **Ctrl+S** to save or **Esc** to cancel.
[Standalone form controls](../mcp/elicitations.md#form-controls) also apply.

- `fast-agent config display` edits `logger` settings for console display, Markdown rendering, streaming, and prompt marks. Set the Live display and View Mode under [`tui`](config_file.md#terminal-display-settings) in `fast-agent.yaml`.
- `fast-agent config shell` edits shell execution and file preview settings.

!!! tip "Environment variables"
    The table below lists the matching environment variable for each setting.
    For nested settings, uppercase the path and join segments with double
    underscores (`logger.code_theme` becomes `LOGGER__CODE_THEME`). An explicit
    value in the loaded YAML takes precedence over the environment variable.

--8<-- "docs/docs/_generated/tui_runtime_reference.md"

See the [Configuration Reference](config_file.md) for the full set of settings.
