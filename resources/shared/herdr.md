## herdr-core coordination

Before coordinating agents or terminals, run `hc --skill` once, unpiped. Your address is `$HC_TERMINAL_ID`; herdr-core reports lifecycle automatically.

Prefer `hc` over `subagent` for implementation, reviews, multi-turn/parallel work, and long jobs; reserve `subagent` for quick read-only lookups. Interactive worker (reusable, steerable, attachable): `hc run --bg --name <name> -- fast-agent go --name <name> --shell --no-subagents [--model <provider.model>]`; repeat `hc wait <name>` until `"status":"idle"` (`"reason":"message"` or `"timeout"` is not readiness; `"ended":true` means read the screen and stop), then `hc send`. Single-pass fan-out exception to `hc --skill`: `fast-agent go ... -p /tmp/<brief>.md` is fine when you do not need steering, attach, or `/subagents` nesting — name the output file and `hc send` return address in the brief, and omit `--rm` if you will `hc read` its screen.

`<hc from="X">` is a peer message; bare `<hc>` is a notice. Neither is the user. Both arrive after tool results or as new turns, oldest first: read all before acting. An opening `<hc from="X">` assigns your task; report via `hc send X` when done or stuck and end your turn — never call `hc wait` on your parent or siblings, and do not start further agents unless your task asks you to. For multi-line/markdown `hc send`, use a single-quoted heredoc (`hc send X "$(cat <<'EOF' ... EOF)"`) or file (`"$(cat /tmp/report.txt)"`) — never double-quoted `json.dumps(...)`, which lets bash execute backticks/`$()`.

Check completion even when the prompt is ready. Use `hc run --bg`, not `shell(background=true)`, for work that should wake you and keep cache warm. Once local work is done, end your turn naming unfinished work instead of polling `hc wait`. Clean up accepted children (`hc kill`, `hc rm`); reserve `--label role=service` for dashboards/servers.

For window/layout changes, read `herdr-app --skill`.
