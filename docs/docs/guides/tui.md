---
title: Using the TUI
description: Choose a terminal view, try keyboard shortcuts, inspect an MCP call and generate an image.
social:
  title: Using the TUI
  tagline: Explore shortcuts, inspect tool calls and generate images.
  alt: fast-agent social card — Using the TUI
---

# Using the TUI

## Choose a terminal view

`fast-agent go` starts in **Live fullscreen** with **Minimal** detail on supported
terminals. Press **F3** to cycle **Minimal → Calm → Detail**. You can also
[expand a single tool call](#inspect-an-mcp-call) without leaving Minimal.

- **Scrollback** keeps output in your terminal history. Switch with **Ctrl+O**
  or start with `fast-agent go --live-mode scrollback`.
- **Classic** is available with `fast-agent go --tui` [until 0.12.0](migrating-to-0-11.md).

fast-agent waits for MCP startup and tool discovery to finish before sending
your first message to the model.

## Prompt shortcuts

Press **?** at an empty prompt for shortcut hints. Press **Esc** to return.

![Live shortcuts showing Minimal detail, the current send key and navigation keys](../assets/tui/composer-shortcuts.png)

**Enter** sends a message and **Ctrl+J** adds a line. Press **Ctrl+T** to
toggle multiline mode, where **Enter** adds a line and **Ctrl+J** sends.

Type `^` to attach a file or search for a model:

- `^file:README.md` attaches the file to your next message. **Alt+V** pastes a clipboard image.
- `^m:sol` searches for matching models. **Tab** inserts the model name into
  your prompt. To change the model you're chatting with, use `/model switch` instead.

## Slash commands

Type `/` to see commands, then keep typing to filter. Use **↑** and **↓** to
choose a match and **Tab** to complete it.

![Typing a slash opens suggestions with descriptions for /mcp, /copy, /connect and more](../assets/tui/composer-commands.png)

| Try | What it does |
| --- | --- |
| `/model` | Show the current [model and its settings](../models/index.md). |
| `/mcp` | Check connections or [connect a server](#inspect-an-mcp-call). |
| `/tools` | Browse [tool definitions](../ref/terminal.md#inspecting-tool-schemas) without calling them. |
| `/skills` | Browse [skills](skills.md) available to your agent. |
| `/history review` | Read the last turn, including output shortened in the transcript. |
| `/copy` | Copy the latest response or code. |
| `/image-gen` | [Choose an image model](#generate-an-image-with-image-gen) or turn image tools on and off. |
| `/help` | Show command help. |

## Inspect an MCP call

To see how the model finds and calls a Hugging Face tool, start a session with
[programmatic tool calling](../ref/config_file.md#programmatic-tool-calling-ptc)
and tool search enabled (macOS or Linux):

```bash
fast-agent go --ptc-search
```

At the prompt, [connect to the server](../mcp/client-servers.md#runtime-mcp-commands)
and sign in to Hugging Face if asked:

```text
/mcp connect https://huggingface.co/mcp?bouquet=ptc --name hf
```

Ask **Who am I on Hugging Face?** In Minimal, you can see the `whoami` search,
the tool call and the answer.

![Minimal shows one match for whoami and a successful hf.hf_whoami call](../assets/tui/whoami-minimal.png){ #inspect-sandbox-calls-in-fullscreen }

1. Press **Shift+↑** to focus the latest tool group. **↑** alone recalls a prompt.
2. Press **Enter** to open the group.
3. Press **↓** to select the search step, then **Enter** to see the code.
   Keep pressing **↓** until you reach `hf.hf_whoami` and press **Enter** again.
4. Press **Esc** to return to the prompt, leaving both steps open.

![Expanded steps show the Python search_tools query, the hf__hf_whoami call and its JSON result](../assets/tui/whoami-expanded.png)

Here the model used `search_tools()` to find the function, then called
`hf__hf_whoami()` to get the profile. Your model may take different steps.

*The screenshots show a scripted model calling a local MCP server with a fictional account.*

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
