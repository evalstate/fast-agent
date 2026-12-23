---
title: Migrating to 0.11
description: Choose a terminal view and migrate from the classic interactive interface.
---

# Migrating to 0.11

[Live](tui.md#choose-a-terminal-view) is now the default terminal interface. Interactive sessions on capable
terminals start in **fullscreen** with **Clean** View Mode. Fullscreen uses the
alternate screen, so the transcript does not go into native terminal history.
Press **Ctrl+O** to switch views, or start in scrollback to keep output in your
terminal history from the first turn.

| Run | What you get |
| --- | --- |
| `fast-agent go` on a capable interactive terminal | Live fullscreen, respecting your configured display and View Mode. |
| `fast-agent go --live-mode scrollback` | Live in the primary terminal buffer with native scrollback and selection. |
| `fast-agent go --tui` | Classic interactive interface. Available in 0.11.x; removed in 0.12.0. |
| `fast-agent go -m "…"` or `fast-agent go -p prompt.md` | [Output-only Live scrollback](../ref/go_command.md#terminal-display) on a non-dumb stdout TTY, even when stdin is redirected. No interactive composer. Keeps the turn receipt even if Clean is configured. |
| One-shot with redirected stdout, `TERM=dumb`, or `--quiet` | Final text once, with no Live display. Structured output remains JSON-only. |

Existing quiet or non-TTY interactive runs still use the compatibility fallback.
Explicit `--live` and `--live-mode` still require an interactive terminal; don't
add them to one-shot scripts.

If you used `--no-live`, `--live=off`, or `tui.live: false` (also settable via
`TUI__LIVE=false`), these still select the classic interface for interactive runs
in 0.11.x. The old flags are hidden from help. Before upgrading to 0.12.0, remove
these opt-outs or use `--live-mode scrollback` if you want native history. To make
that your interactive default, set `tui.live_mode: scrollback` in `fast-agent.yaml`.

If you exported `TUI__LIVE=true` or `TUI__LIVE_MODE=workbench`, you can remove
them: Live fullscreen is now the default. Keep `TUI__LIVE_MODE=scrollback` if you
prefer native history and haven't set `tui.live_mode` in YAML.

For scripts, keep `--message` or `--prompt-file`; no display flag is required.
Use `--quiet` for final text on a terminal, or
[`--json-schema`](../ref/go_command.md#machine-readable-json-output) for a
machine-readable response.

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
for the current session. Use `/view compact` to show receipts; `/compact` still
compacts conversation history.
