---
title: Migrating to Live
description: Choose a terminal view and migrate from the classic interactive interface.
---

# Migrating to Live

[Live](tui.md#choose-a-terminal-view) became the default in 0.11. Version 0.12.0
removes the classic interface. On a supported terminal, Live starts in
**fullscreen** with **Clean** View Mode. Fullscreen uses the alternate screen.
On POSIX terminals, press **Ctrl+O** in chat to switch views, or start in
scrollback to keep output in your terminal history from the first turn.
Windows uses fullscreen for chat.

| Run | What you get |
| --- | --- |
| `fast-agent go` on a capable interactive terminal | Live fullscreen, respecting your configured display and View Mode. |
| `fast-agent go --live-mode scrollback` on POSIX | Live in the primary terminal buffer with native scrollback and selection. |
| `fast-agent go -m "…"` or `fast-agent go -p prompt.md` | [Output-only Live scrollback](../ref/go_command.md#terminal-display) on a non-dumb stdout TTY, even when stdin is redirected. No interactive composer. Keeps the turn receipt even if Clean is configured. |
| One-shot with redirected stdout, `TERM=dumb`, or `--quiet` | Final text once, with no Live display. Structured output remains JSON-only. |

## Upgrading to 0.12.0

- Remove `--tui`, `--no-live` and `--live=off` from launch commands.
- Remove `tui.live` and `tui.completion_menu_reserved_lines` from YAML. Unset
  `TUI__LIVE` and `FAST_AGENT_DISABLE_TURN_INPUT`. These settings have no effect.
- In Python, call `await agent.interactive()` to let fast-agent choose a display
  based on the terminal's capabilities.

To keep native history, use `--live-mode scrollback`, set
`tui.live_mode: scrollback` in `fast-agent.yaml`, or export
`TUI__LIVE_MODE=scrollback`.

Quiet and non-TTY interactive runs read one message per line and print plain
replies. Explicit `--live` and `--live-mode` require an interactive terminal.
For one-shot scripts, keep `--message` or `--prompt-file` without a display flag.
Use `--quiet` for final text on a terminal, or
[`--json-schema`](../ref/go_command.md#machine-readable-json-output) for a
machine-readable response.

### Pickers, forms and plugins

- The [model picker](../models/index.md#model-picker-and-defaults) uses the
  same keys in both views and during setup. Letters search immediately. Replace
  **q** with **Esc** to exit and **c** with **Alt+A** or **Ctrl+L** to change
  catalog scope. **Esc** clears a filter first.
- In [reference setup](../models/index.md#set-a-model-reference), type to find
  a name or model and use **↑** and **↓** to move. **Delete** then **Enter**
  removes the highlighted assignment. **x** searches, and **Backspace** edits
  the filter.
- Use **Tab** to move between fields and **Ctrl+S** to submit a
  [form](../mcp/elicitations.md#form-controls). In Python, use `await form(...)`
  inside Live. Remove imports of `fast_agent.ui.ELICITATION_STYLE`.
- [Plugin commands](../agents/plugins.md#interactive-pickers) can use
  `ctx.run_sheet` in both views. If you use Session Finder, [update to 0.6.0
  or later](../agents/plugins.md#plugins-with-their-own-terminal-ui) to keep
  cross-workspace search without installing Prompt Toolkit.

## View Mode names and defaults

Interactive Live now defaults to **Clean**, which groups related steps and hides
the receipt after each turn. To keep the previous default with receipts, set
[`tui.detail`](../ref/config_file.md#terminal-display-settings) to `compact`.

Existing `tui.detail` and `TUI__DETAIL` values still work, as do the old slash
commands. No configuration change is required if you already set a preference.

| Old value | New value | Old command | Current command |
| --- | --- | --- | --- |
| `none` | `clean` | `/none` | `/view clean` |
| `minimal` | `compact` | `/minimal` | `/view compact` |
| `calm` | `standard` | `/calm` | `/view standard` |
| `detail` | `detailed` | `/detail` | `/view detailed` |

Use **F3** or **Shift+F3** to cycle [View Modes](../ref/terminal.md#working-in-live)
for the current session. Use `/view compact` to show receipts. The `/compact`
command still compacts conversation history.
