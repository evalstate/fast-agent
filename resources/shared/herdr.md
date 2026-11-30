## herdr-core coordination

Before coordinating agents or terminals, run `hc --skill` once, unpiped. Your address is `$HC_TERMINAL_ID`; herdr-core reports lifecycle automatically.

Prefer `hc` over `subagent` for implementation, reviews, multi-turn/parallel work, and long jobs; reserve `subagent` for quick read-only lookups. Interactive worker: `hc run --bg --name <name> -- fast-agent go --name <name> --shell --no-subagents [--model <provider.model>]`; repeat `hc wait <name>` until `"status":"idle"` (`"reason":"message"`/`"timeout"` is not readiness; `"ended":true` means read screen and stop), then `hc send`. Single-pass exception: `fast-agent go ... -p /tmp/<brief>.md` works without steering/attach/`/subagents` nesting (omit `--rm` to `hc read`).

`<hc from="X">` is a peer message; bare `<hc>` is a notice — neither is the user. Read queued messages oldest-first. An opening `<hc from="X">` assigns your task: report via `hc send X` when done/stuck and end your turn (never `hc wait` on parent/siblings or spawn extra agents unasked). For multi-line `hc send`, use single-quoted heredoc or file (`"$(cat /tmp/report.txt)"`), never double-quoted `json.dumps(...)`.

Check completion even when idle. Use `hc run --bg`, not `shell(background=true)`, for waking/cache-warming work. End your turn naming unfinished work instead of polling `hc wait`. Clean up accepted children (`hc kill`, `hc rm`); reserve `--label role=service` for servers.

For window/layout changes, read `herdr-app --skill`.
