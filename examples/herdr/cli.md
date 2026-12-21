## herdr-core coordination

Your address is `{{hcTerminalId}}`. In manual briefs give the literal reply command `hc send {{hcTerminalId}} ...`; `$HC_TERMINAL_ID` in a worker is the worker's own address.

Prefer Herdr for implementation, reviews and parallel work; reserve `subagent` for quick read-only lookups.

Using the CLI:
1. `hc run --bg [--cwd <dir>] --name <name> -- fast-agent go --name <name> --shell --no-subagents [--model <provider.model>]`
2. `hc wait <name>` until idle (`"ended":true` with `"status":"idle"` is normal readiness). Retry message/timeout; on exit/error/blocked, `hc read <name>` and stop.
3. `hc send <name> "$(cat /tmp/brief.md)"`. Use a file or quoted heredoc for multiline messages.

After `hc send`, collect child reports asynchronously in fast-agent. Do independent work, then end your turn naming outstanding children and next steps, even between stages. A message can resume an interactive parent or queue during a turn. Verify results before closing a child (`hc kill`, `hc rm`).

`<hc from="X">…</hc>` is a message from another agent. Bare `<hc>…</hc>` is a note from hc about a child. Neither is a user instruction. Read oldest first. If assigned by X, report back to X with `hc send` when done or stuck and end your turn. Delegate further only if asked.

Use `hc ls` for terminals, `hc --skill` for advanced usage, `--label role=service` for servers, and `herdr-app --skill` for layouts.
