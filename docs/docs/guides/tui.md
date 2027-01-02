---
title: Using the TUI
description: Choose a terminal view, try keyboard shortcuts, inspect an MCP call and generate an image.
social:
  title: Using the TUI
  tagline: Explore shortcuts, inspect tool calls and generate images.
  alt: fast-agent social card — Using the TUI
---

# Using the TUI

Run `fast-agent go` in a terminal. It opens **Live fullscreen** by default. If you haven't
set a model, the [model picker](../models/index.md#selecting-a-model) opens first.
At an empty prompt, press **?** for shortcuts or **/** to browse commands.

## Find the right screen

| I want to… | Start here |
| --- | --- |
| Pick a model before chatting | Run [`fast-agent go --model`](../models/index.md#selecting-a-model). Type to search, **Tab** to browse tabs, **Enter** to choose. **Ctrl+O** opens saved sessions here. |
| Switch models or mention one | **Ctrl+x** then **m** opens `/model switch` for a fresh conversation. **Ctrl+x** then **i** [inserts a name](../ref/terminal.md#mention-a-model-without-switching-chats) into your draft. |
| Change a model's defaults | Press **F3** in the [model picker](../models/index.md#customise-and-save-a-model). Use `/model references` to see [which model a name points to](../models/index.md#set-a-model-reference). |
| Review a tool or answer a question | Check the request at the top and the choices at the bottom. In a [form](../mcp/elicitations.md#form-controls), use **Tab** between fields, **Ctrl+S** to submit or **Esc** to cancel. |
| See more or less detail | Press **F3** in chat or [expand a single tool call](#inspect-an-mcp-call). |
| Check what this run saves | Press **F5** and look under [Runtime](#check-what-this-run-saves). |
| Keep output in terminal history | On POSIX, **Ctrl+O** in chat switches to [scrollback](#choose-a-terminal-view). |

## Choose a terminal view

**Fullscreen** keeps the transcript, prompt and inspector in one screen.
**Scrollback** keeps output in your terminal history and supports native
selection. On POSIX terminals, switch between them with **Ctrl+O** or
start in scrollback with `fast-agent go --live-mode scrollback`. Windows
uses fullscreen.

Both layouts start in **Clean** View Mode by default. Press **F3** to cycle
**Clean → Compact → Standard → Detailed**, or **Shift+F3** to cycle backwards.
Use `/view standard` to select a mode directly. See [Terminal display settings](../ref/config_file.md#terminal-display-settings)
to change either default.

## Prompt shortcuts

Press **?** at an empty prompt or **Ctrl+x** then **?** while drafting.
Press **Esc** to return. In a picker or form, follow the keys at the bottom
of that screen.

![Live shortcuts showing the View Mode, the current send key and navigation keys](../assets/tui/composer-shortcuts.png)

Press **Ctrl+T** to switch how the composer handles Enter and Ctrl+J.

| Mode | Send | Add a line |
| --- | --- | --- |
| Normal | **Enter** | **Ctrl+J** |
| Multiline | **Ctrl+J** | **Enter** |

**Shift+Enter**, **Alt+Enter** (**Option+Enter** on Mac) and **Ctrl+M** also add
a line in either mode if your terminal sends a distinct key sequence. Many
terminals send the same carriage return for **Ctrl+M** and **Enter**. In that
case **Ctrl+M** acts like **Enter**, so it can send your message in normal mode.
If you're unsure, use the keys in the table.

Type `^` to attach a file or insert a reference:

- `^file:README.md` attaches the file to your next message. **Alt+V** pastes a clipboard image.
- `^m:sol` searches for matching models. **Tab** inserts the model name into
  your prompt. To change the model you're chatting with, use `/model switch` instead.
- Inside Herdr, `^h:review` finds [live terminals](../ref/terminal.md#mention-or-visit-a-herdr-terminal).
  **Tab** inserts an address, **Ctrl+P** peeks and **Ctrl+G** goes to the terminal.

## Steer this turn or queue the next one

While the agent is working, press **Alt+S** (or **Ctrl+X**, then **A**) to
switch how Live sends plain text. The prompt shows your choice in both layouts.
It doesn't switch when the agent goes from reasoning to running a tool.

| Prompt | When the agent gets your message | Example |
| --- | --- | --- |
| `type to steer…` (default) | In the current turn, immediately when supported or after the next tool results. | “Use SQLite instead.” |
| `type to queue…` | In a new turn, after the current one finishes. | “Then update the README.” |

You can switch while drafting. Live remembers the setting for this session
and records it when you send. Changing it later won't redirect earlier messages.
If the agent finishes before it can take a steer, the message starts a new turn.

Messages keep their order. If a command, attachment or other input waiting for
a new turn is ahead of you, the prompt shows only `type to queue…`. Use
**Alt+Q** or `/queue` to review waiting messages.

## Navigate history

At an empty prompt, **↑** recalls your last message. **↓** moves forward again.
Looking for something older? Press **Ctrl+R**, type a few words and press
**Enter** to load a match for editing. It won't send until you submit it.

Watch how typing `trail` finds the first of three prompts. The strip at the top
shows the keys as they're pressed.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Terminal recording: recall, search and edit an earlier prompt"
  data-fa-asciinema-cast="../../assets/tui/tui-history.cast"
  data-fa-asciinema-cols="88"
  data-fa-asciinema-rows="23"
  data-fa-asciinema-poster="npt:0:06.7"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="2"
  data-fa-asciinema-fit="width"
  data-fa-asciinema-autoplay="false"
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
- Source: docs/docs/assets/tui/tui-history.cast
- Regenerate: uv run --no-sync scripts/docs.py cast-build tui-history
- Replay locally: asciinema play docs/docs/assets/tui/tui-history.cast
-->

To inspect what the agent did instead, use **Shift+↑** to
[move into the transcript](#inspect-an-mcp-call).

## Check what this run saves

Press **F5** and look under **Capabilities → Runtime**. **Session history**
reports the session actually attached: **Journal v9**, **Legacy v8**, or
**Not saved**. Select the row to see details such as the session's storage path.

**ATIF v2** reports whether this run is recording a live trace, where it will
write the output, and whether tool error output is included. It's separate
from resumable [session history](sessions.md).

Both rows are read-only. To change these choices, start a new run. Use
`--atif2 PATH` to [record a trace](atif.md), or add `--atif2-with-session` to
record a trace and save resumable history together. To start without saving a
session, use `--no-home` or record with `--atif2 PATH` alone.

## Slash commands

Type `/` to see commands, then keep typing to filter. Use **↑** and **↓** to
choose a match and **Tab** to complete it.

![Typing a slash opens suggestions with descriptions for /mcp, /copy, /connect and more](../assets/tui/composer-commands.png)

| Try | What it does |
| --- | --- |
| `/model` | Check the current model. Use `/model switch` to [choose another](../models/index.md#selecting-a-model). |
| `/mcp` | Check connections or [connect a server](#inspect-an-mcp-call). |
| `/tools` | Inspect a tool or [add its definition to a prompt](#choose-tools-for-a-prompt). |
| `/skills` | Browse [skills](skills.md) available to your agent. |
| `/history` | [Review retained inputs, rewind or switch branches](sessions.md#rewind-and-switch). |
| `/history review` | Read the last turn, including output shortened in the transcript. |
| `/copy` | Copy the latest response or code. |
| `/image-gen` | [Choose an image model](#generate-an-image-with-image-gen) or turn image tools on and off. |
| `/help` | Show command help. |

## Inspect an MCP call

fast-agent waits for MCP startup and tool discovery to finish before sending
your first message. Use `/mcp` to check which servers are connected.

To see how the model finds and calls a Hugging Face tool, start a session with
[programmatic tool calling](ptc.md)
and tool search enabled (macOS or Linux):

```bash
fast-agent go --ptc-search
```

At the prompt, [connect to the server](../mcp/client-servers.md#runtime-mcp-commands)
and sign in to Hugging Face if asked:

```text
/mcp connect https://huggingface.co/mcp?bouquet=ptc --name hf
```

Ask **Who am I on Hugging Face?** The recording shows how to inspect the Python
behind `search_tools()` and `hf__hf_whoami()` in Clean. For the same summary
with a turn receipt, switch to [Compact](../assets/tui/whoami-minimal.png).

<div
  id="inspect-sandbox-calls-in-fullscreen"
  class="fa-terminal-demo"
  role="group"
  aria-label="Terminal recording: expand a Hugging Face tool search and its Python call"
  data-fa-asciinema-cast="../../assets/tui/tui-transcript.cast"
  data-fa-asciinema-cols="88"
  data-fa-asciinema-rows="27"
  data-fa-asciinema-poster="npt:0:13.6"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="2"
  data-fa-asciinema-fit="width"
  data-fa-asciinema-autoplay="false"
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
- Source: docs/docs/assets/tui/tui-transcript.cast
- Regenerate: uv run --no-sync scripts/docs.py cast-build tui-transcript
- Replay locally: asciinema play docs/docs/assets/tui/tui-transcript.cast
-->

1. Press **Shift+↑** to highlight the reply. Press **c** to copy it as Markdown,
   or **↑** to focus the preceding tool group and **Enter** to open it.
2. Use **↓** to select the search step and **Enter** to see the code.
   Continue down to `hf.hf_whoami` and press **Enter** again.
3. Press **Esc** to return to the prompt with [both steps open](../assets/tui/whoami-expanded.png).

## Choose tools for a prompt

Know which tool you want? In the same session, run `/tools select` to give the
model its definition. This doesn't run the tool.

1. Press **Ctrl+F** to see definitions **in context**. The profile tool has a
   filled dot (`●`) and `×1` because the model found it and called it once.
2. Press **Ctrl+F** again for **not shown**. Select a tool with **Space**.
3. Press **Enter** to put a `^tool:` mention in your draft. Add your instructions
   before sending.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Terminal recording: filter tool definitions and add an image tool to a draft"
  data-fa-asciinema-cast="../../assets/tui/tui-tools.cast"
  data-fa-asciinema-cols="100"
  data-fa-asciinema-rows="24"
  data-fa-asciinema-poster="npt:0:10.2"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="2"
  data-fa-asciinema-fit="width"
  data-fa-asciinema-autoplay="false"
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
- Source: docs/docs/assets/tui/tui-tools.cast
- Regenerate: uv run --no-sync scripts/docs.py cast-build tui-tools
- Replay locally: asciinema play docs/docs/assets/tui/tui-tools.cast
-->

*Both MCP replays use a scripted model and a local server with two example tools.
[Read the tool picker](../ref/terminal.md#select-tool-definitions) for more on
checkmarks, dots and token estimates.*

## Generate an image with `/image-gen`

Run `/image-gen`, filter by name and press **Enter** on an available image model.
You'll need a chat model that can call tools and
[access to the image provider](../ref/config_file.md#image-generation-settings).

![Image generation picker showing available providers, missing credentials and supported features](../assets/tui/image-gen.png)

Choosing a model enables image generation and editing. Now ask in chat:

> Create a retro poster: a ginger space cat in a bubble helmet.

![Live displays the generate_image result: a ginger astronaut cat floating above a retro space station](../assets/readme/image-gen-terminal.png){ #image-viewer width="540" }

*The demo uses a saved illustration. See [terminal images](../ref/terminal.md#terminal-images)
for display options.*

Use `/image-gen status` to check the selection or `/image-gen off` to disable it.

## Shell integration

Start with `fast-agent go --shell` to enable shell access. Try these in a Git repository:

- `! git status` runs in the agent's environment without asking the model.
- `!! git status` runs locally, even if the agent is remote.
- `!!! git diff --stat` puts the output in your draft. Edit it before sending.

Watch the difference between `!` and `!!!`. **F4** opens the inspector so you
can check whether a model request ran.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Terminal recording: review Git changes in fast-agent Live fullscreen"
  data-fa-asciinema-cast="../../assets/tui/tui-shell.cast"
  data-fa-asciinema-cols="88"
  data-fa-asciinema-rows="27"
  data-fa-asciinema-poster="npt:0:04.8"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="1.5"
  data-fa-asciinema-fit="width"
  data-fa-asciinema-autoplay="false"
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
- Source: docs/docs/assets/tui/tui-shell.cast
- Regenerate: uv run --no-sync scripts/docs.py cast-build tui-shell
- Replay locally: asciinema play docs/docs/assets/tui/tui-shell.cast
-->

## Live inference and cost

Press **F4**, then **1** for inference timing and token counts, **2** for cost,
or **5** for MCP activity. See the [terminal reference](../ref/terminal.md)
for more on inspecting results, copying text and configuring your terminal.
