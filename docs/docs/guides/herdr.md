---
title: Working with Herdr
description: Use fast-agent inside herdr-core (hc) terminals for live status, background workers, cache warming, remote machines, and session recovery.
social:
  title: Working with Herdr
  tagline: Persistent terminals and multi-agent workflows with hc.
  description: How fast-agent integrates with herdr-core (hc) — visual indicators, delegation patterns, templates, remote machines, and human takeover.
  alt: fast-agent social card — Working with Herdr
---

# Working with Herdr

Herdr is the recommended way to use fast-agent, and is the preferred
way to manage multi-agent sessions and sub-agents.

`fast-agent` can use herdr to delegate work, provide callbacks and
manage cross-agent communication, with built-in wait indicators and
cache warming.

## Getting started

Open a terminal in [Herdr](https://herdr.dev) or
[herdr-core](https://github.com/herdrdev/herdr-core) (`hc`).
Start fast-agent with local shell access:

```sh
fast-agent go -x
```

Look for `herdr: t2` next to `cwd` at startup. To find your terminal ID
later, press **?** at an empty prompt and look under **env**.

## Mention a terminal with `^herdr:`

In the live prompt, type `^herdr:` (or `^h:`) to list other live terminals.
Keep typing to filter by address, worker name, agent, space, tab, folder or
conversation title. Use **↑** and **↓** to select a terminal.

For example, type `Ask ^herdr:review` and press **Tab** or **Enter** to
replace the reference with the selected address, such as `Ask t27` or
`Ask laptop/t27`. This only edits your draft. It doesn't send a message
to the worker or submit the prompt.

With a terminal selected, you can also check on it without editing the draft:

- **Ctrl+P** opens a peek over the current tab.
- **Ctrl+G** focuses the terminal's pane, or peeks if it has no pane.
- **Esc** closes the menu.

These navigation shortcuts need a running Herdr app. If you're viewing
fast-agent from another machine, set `FAST_AGENT_HERDR_APP_MACHINE` to
the viewer's name from `hc machine ls`, for example:

```sh
FAST_AGENT_HERDR_APP_MACHINE=laptop fast-agent go -x
```

The shortcuts now use the app on `laptop`. Inserted addresses still work
from the machine running fast-agent. See the [terminal reference](../ref/terminal.md#mention-or-visit-a-herdr-terminal)
for setup requirements and executable paths.

## Built-in worker tools

Inside `hc`, interactive sessions with a local shell get five tools.
No plugin is required. To keep shell access but turn off the tools and
their instructions, use:

```sh
fast-agent go -x --no-herdr
```

This leaves status reports and wake-ups on. The shell can still run `hc`.
`--no-subagents` controls in-process subagents separately.

Try asking:

> Start a worker called `review` to check my diff for missing tests.
> Don't edit any files. Report back with file names and line numbers.

| Tool | What the agent can do |
|---|---|
| `herdr_delegate` | Start a worker in its own terminal and send it a brief. |
| `herdr_list` | List workers or discover installed role templates. |
| `herdr_read` | Read a worker's screen and scrollback. |
| `herdr_send` | Send a follow-up or reply to a parent. |
| `herdr_close` | Stop and remove a worker. |

`herdr_delegate` returns after submitting the brief. A reply can resume an
interactive parent or queue during a turn. Collect child reports asynchronously.
Even `started: true` can mean the recipient was already working. Verify
completion from the report and artifacts, not the send receipt. With
fast-agent’s built-in Herdr tools, a coordinator can message its direct child
agents. A delegated fast-agent worker gets just one **Herdr tool**,
`herdr_send`, which checks that the target is its parent.

This restriction applies to `herdr_send`, not to the shell. A worker with shell
access to `hc` can use `hc send` to message other terminals, including siblings.

If the tools are missing, check `/events status`. You need `hc` on `PATH`,
`HC_TERMINAL_ID` and `HC_TERMINAL_SOCKET`. For a one-shot run (`-m` or `-p`),
add `--herdr` explicitly. The command won't stay open for replies.

### Reports from background scripts

Herdr normally tags messages between agents, but a plain script can send
untagged text. In multiline mode, Enter adds a newline to that text instead
of submitting it. To report back to a fast-agent Live session, use this
inside the child script, replacing `t3` with the parent's address:

```sh
hc send t3 "<hc from=\"$HC_TERMINAL_ID\">Ready</hc>"
```

The child expands its own address. Stream and Workbench handle the tagged
report separately from any unfinished draft. Normal pastes are unchanged.

## Check your terminal

Run this in the same pane:

```sh
fast-agent check terminal --image
```

![fast-agent detects Herdr terminal t2, selects Kitty graphics and draws the resolution chart](herdr-check-terminal.png)

Check **Herdr core terminal** for the ID. Here, **Reported Kitty / Sixel**
is `True / False`. You can read the small text and see the fine stripes.
If the chart is missing, check the [image settings](../ref/terminal.md#images-and-documents)
for your outer terminal.

## Follow a worker

Press **F4**, then **3** for **Tasks & Queue**. Here, `docs-check` and
`cli-check` both show `wake`. Either can start the next turn.

![Tasks & Queue shows docs-check and cli-check as wake sources](herdr-coordination.png)

Reports appear under `hc` in the transcript. If you're typing when a
report arrives, fast-agent restores your draft afterwards.

![Both checks have reported back and the waiting badge has cleared](herdr-report-back.png)

Watch both checks run in `hc` terminals. The model replies are scripted.

<div
  class="fa-terminal-demo"
  data-fa-asciinema-cast="../../assets/herdr/herdr-wake-loop.cast"
  data-fa-asciinema-cols="120"
  data-fa-asciinema-rows="23"
  data-fa-asciinema-poster="npt:0:07"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="2.8"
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
- Source: docs/docs/assets/herdr/herdr-wake-loop.cast
- Replay locally: asciinema play docs/docs/assets/herdr/herdr-wake-loop.cast
-->

- `/events status` lists tasks that can wake the session and counts services.
- `/subagents list` shows saved worker sessions under their parent.
- `warm next HH:MM` shows the next [prompt-cache refresh](cache_warming.md).
- `--atif2 run.atif.jsonl` [records local workers](atif.md#record-local-herdr-workers)
  under `run.children/`.

## Check worker costs

Press **F4**, then **2** for **Cost**. Each indented row is already included
in the turn total. In this example, `verify` (Codex) and `count` (Claude)
worked on both turns. The second turn counts only their new calls, plus the
main agent and the new fast-agent worker, `audit`.

![The Cost tab shows the main agent, fast-agent, Codex and Claude across two turns, with calls, input, cached input, output and estimated costs](herdr-worker-costs.png)

In a saved Live session, fast-agent can read usage from local Claude Code
and Codex CLI sessions launched through `hc`. If Codex uses a shared daemon,
start the worker with `codex --no-daemon` so fast-agent can match its session.
`≈` marks a list-price estimate, not a bill. See
[Live inference and cost](../ref/terminal.md#live-inference-and-cost) for
how matching works and how to disable it.

To add support for another CLI, start with the
[harness registry](https://github.com/evalstate/fast-agent/blob/main/src/fast_agent/integrations/harnesses/__init__.py).
The example at the top shows how to register an executable, its aliases
and an optional usage reader.

## Take over a worker

Click the worker in Herdr or attach from another terminal:

```sh
hc ls
hc attach review
```

If the worker shows `blocked`, check for a login or a question. Answer it,
then press **Ctrl+\\** to detach. The worker keeps running.

Use `hc read review` to check the screen without attaching. To ask a
follow-up, run `hc send review "Check the timeout case too."`

## Reuse a reviewer

Workers use the parent's model by default. To use a different model,
ask for it by name or save a role template:

```markdown title="~/.config/herdr-core/templates/reviewer.md"
---
name: reviewer
description: Read-only code reviewer
command: fast-agent go -x --no-subagents --model 'codexresponses.gpt-6.3-astra?reasoning=high'
---
Review the diff. Don't change files. Report findings to your parent.
```

Run `hc templates` to check the name. Ask fast-agent to use the `reviewer`
template and keep the worker open for the next round of changes. A template
runs its own command, so only use templates you trust.

To set defaults for all coordinators, put them in
`~/.fast-agent/AGENTS.herdr.md` (or `$FAST_AGENT_HOME/AGENTS.herdr.md`):

```markdown
Use the reviewer template for code reviews.
Give each worker a separate worktree if they're editing files in parallel.
```

## Run a service

For a dev server, use a background terminal instead of a worker:

```sh
hc run --bg --name preview --label role=service --outlive-parent --no-notify -- npm run dev
```

In this example, `--outlive-parent` keeps the server running after the parent
exits. `--no-notify` suppresses its exit note. `role=service` lists it
separately from jobs the parent is waiting on. Stop it with `hc kill preview`
and remove it with `hc rm preview`.

Leave the service label off finite jobs, including readiness checks.

## Work on another machine

After `hc machine add`, use the machine name to run a command or read
a terminal:

```sh
hc exec --on laptop hostname
hc read laptop/t2
```

In Herdr, **Ctrl+V** uploads a clipboard image to the remote machine.
fast-agent attaches it for models that accept images. **Alt+V** reads
the clipboard on the machine running fast-agent.

## Resume after a restart

With `herdr-core` 0.1.23 or later, run `hc keep t2` to keep a terminal
across restarts. Replace `t2` with your terminal ID. Herdr can
[reopen the saved session](../ref/terminal.md#terminal-program-resume-osc-7577).
It won't replay an interrupted model call or restart workers you didn't keep.

If you get a shell instead, start fast-agent in the same terminal.
When it finds an interrupted session or stopped children, choose:

- **r** to resume the session.
- **c** to remove children marked `stopped_by_restart`, then resume or start fresh.
- **n** to start fresh without removing stopped children.

## Configure the tools

```yaml title="fast-agent.yaml"
herdr:
  enabled: auto  # or true / false
```

Set `herdr: false` on an individual AgentCard to disable the tools.
Omitting `{{herdrInstructions}}` from a [custom prompt](../agents/instructions.md)
removes the guidance only.
