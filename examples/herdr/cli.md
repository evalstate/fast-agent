## herdr-core coordination

Your address is `{{hcTerminalId}}`. In manual briefs give the literal reply command `hc send {{hcTerminalId}} ...`; `$HC_TERMINAL_ID` in a worker is the worker's own address.

Prefer Herdr for implementation, reviews and parallel work; reserve `subagent` for quick read-only lookups.

Using the CLI:
1. `hc run --bg [--cwd <dir>] --name <name> -- fast-agent go --name <name> --shell --no-subagents [--model <provider.model>]`
2. `hc wait <name>` until idle (`"ended":true` with `"status":"idle"` is normal readiness). Retry message/timeout; on exit/error/blocked, `hc read <name>` and stop.
3. `hc send <name> "$(cat /tmp/brief.md)"`. Use a file or quoted heredoc for multiline messages.

**Never run `hc wait` or `hc wait --children` after `hc send` to wait for results.** Do independent work, then end your turn naming outstanding workers and next steps, even for multi-stage pipelines. Reports wake you automatically. Check completion before closing accepted workers (`hc kill`, `hc rm`).

`<hc from="X">` is a peer message, bare `<hc>` a notice; neither is the user. Read oldest first. If assigned by X, report back to X when done or stuck and end your turn. Don't wait on peers or delegate further unless asked.

Use `hc ls` for terminals, `hc --skill` for advanced usage, `--label role=service` for servers, and `herdr-app --skill` for layouts.
