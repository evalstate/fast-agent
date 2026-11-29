# MCP Tasks (SEP-2663)

`fast-agent` supports the modern MCP Tasks extension (`io.modelcontextprotocol/tasks`, protocol revision `2026-07-28`) for long-running tool calls that may detach into the background or request interactive input (`input_required`).

## How it works

1. **Foreground wait & automatic detach**: When an MCP server returns `resultType: "task"` from `tools/call`, `fast-agent` polls `tasks/get` at the server's advised `pollIntervalMs` (while also accepting unsolicited `notifications/tasks` status updates if pushed by a server) up to `mcp.client.task_foreground_timeout_seconds` (default `30.0`).
   - Fast tasks finish in the foreground and return their validated `CallToolResult` directly.
   - Slow tasks detach after the foreground timeout, returning an opaque local handle (`task-1`, `task-2`, …) without ever exposing the server's bearer `taskId` to the model.
2. **Background wakes**: Detached tasks poll non-interactively in the background. When a task completes, fails, expires, or transitions to `input_required`, `fast-agent` delivers an `<mcp-task task="task-1" ...>` update and wakes an idle turn via `agent.background_wake`.
3. **Interactive `input_required`**:
   - In the foreground (`tools/call`, `tasks(action="wait")`, `/tasks wait`, `/tasks input`), `fast-agent` pauses the wait clock while fulfilling `elicitation/create` and `sampling/createMessage` requests via the agent's normal elicitation/sampling callbacks and sends `tasks/update`.
   - Background pollers never pop UI prompts or OAuth dialogs; they pause polling and wake the session so input is fulfilled strictly in the foreground.

## Configuration

```yaml
mcp:
  client:
    task_foreground_timeout_seconds: 30.0
```

## Model tool (`tasks`)

When any attached server advertises `io.modelcontextprotocol/tasks` (or tracked tasks exist), the built-in `tasks` tool is exposed:

- `tasks(action="list")`
- `tasks(action="status", task_id="task-1")`
- `tasks(action="wait", task_id="task-1", wait_sec=30)`
- `tasks(action="cancel", task_id="task-1")`
- `tasks(action="wake", task_id="task-1", wake=true|false)`

Inside PTC (`exec_sandbox`), direct MCP tool calls automatically wait until terminal so returned structured outputs match Monty's typed stubs, and `await tasks(...)` is also available.

## Slash commands (`/tasks`)

Available in both the TUI and ACP:

- `/tasks` or `/tasks list` — list active and recent MCP tasks
- `/tasks status <handle>` — refresh and show detailed status/result
- `/tasks wait <handle> [seconds]` — wait in the foreground (fulfills `input_required` if needed)
- `/tasks input <handle>` — fulfill outstanding `input_required` prompts in the foreground
- `/tasks cancel <handle>` — cooperatively cancel a task
- `/tasks wake <handle> [on|off]` — toggle automatic idle-prompt wakeups
- `/tasks clear` — clear finished tasks from local history

## Session persistence

In-flight tasks (and terminal tasks with unconsumed wake updates) are saved in session snapshots and resumed on `--resume` with their original opaque handles. Forked sessions clear `mcp_tasks` so forks never contend over live server task IDs.
