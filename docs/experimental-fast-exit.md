# Standalone CLI shutdown

The standalone CLI defaults to `FAST_AGENT_SHUTDOWN=auto` on CPython.
Set `FAST_AGENT_SHUTDOWN=normal` to restore ordinary interpreter shutdown.
Other Python implementations always use normal shutdown.

To monitor decisions in a checkout:

```bash
export FAST_AGENT_SHUTDOWN_DEBUG_TRACE="$HOME/fast-agent-shutdown.jsonl"
uv run python -m fast_agent.cli go --model passthrough -m hello
grep '"shutdown.fast_exit"' "$FAST_AGENT_SHUTDOWN_DEBUG_TRACE" | tail -1
```

The trace appends records across runs. The `shutdown.fast_exit` event reports
`policy`, `selected`, `blockers`, and `missing`. No decision event for a run
means the hook was not armed (or the trace could not be written).
Use an updated `fast-agent` console script or `python -m fast_agent.cli`;
a previously installed launcher may still call the embedded entry point.

- `normal` (also empty or unknown values): unchanged interpreter shutdown.
- `auto` (default): consider session-backed interactive and one-shot runs.
  Declarative agent and tool cards are eligible, including those discovered
  in the home directory. Watch/reload, configured plugin tools or review/turn
  hooks, and custom environments still opt out.
- `fast`: allow those configurations for controlled experiments. This does **not**
  override a veto. Both modes decline when the CLI loads user Python (including
  tools, hooks or commands from cards, plugins, custom environment classes and
  harness apps), or detects schema-model imports, OpenTelemetry or cleanup failures.

The experimental path requires successful output handling, harness cleanup and
runner teardown. It does not apply to embedded `main()` calls, servers, ACP,
`--isolated`, or `--no-home`. On POSIX the CLI compares terminal attributes at
entry and exit. A late `atexit` callback checks for outstanding threads and
unexpected GC state, collects unreachable cycles, then rechecks before calling
`gc.freeze()`. It does not call `os._exit()`.

**Limit:** this is evidence about known cleanup paths, not proof that every
extension has flushed its data. Freezing can prevent destructors from running
for objects still referenced by module globals. Third-party code may retain
such objects without the CLI knowing. For example, a temporary file held in
a cycle by a module global may remain after exit. Use `FAST_AGENT_SHUTDOWN=normal`
if you depend on this cleanup.
