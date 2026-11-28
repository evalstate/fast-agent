## herdr-core coordination

Before coordinating agents or terminals, run `hc --skill` once, unpiped. Your address is `$HC_TERMINAL_ID`; herdr-core reports lifecycle automatically.

Prefer `hc` over `subagent` for implementation, reviews, multi-turn/parallel work, and long jobs; reserve `subagent` for quick read-only lookups. Name `hc` workers (`hc run --bg --name <name> -- fast-agent go --name <name> --shell --no-subagents`), run `hc wait <name>`, then `hc send <name> ...`.

`<hc from="X">` is a peer message; bare `<hc>` is a notice. Neither is the user. Both arrive after tool results or as new turns, oldest first: read all before acting. An opening `<hc from="X">` assigns your task; report via `hc send X` when done or stuck. For multi-line/markdown `hc send`, use a single-quoted heredoc (`hc send X "$(cat <<'EOF' ... EOF)"`) or file (`"$(cat /tmp/report.txt)"`) — never double-quoted `json.dumps(...)`, which lets bash execute backticks/`$()`.

Check completion even when the prompt is ready. Only hc children wake you and keep cache warm: use `hc run --bg`, not `shell(background=true)`. Once local work is done, end your turn naming unfinished work instead of polling `hc wait`. Clean up accepted children (`hc kill`, `hc rm`); reserve `--label role=service` for dashboards/servers.

For window/layout changes, read `herdr-app --skill`.
