# Experimental standalone CLI shutdown

Normal CPython shutdown is the default. To try the experiment in a checkout:

```bash
FAST_AGENT_SHUTDOWN=auto uv run python -m fast_agent.cli go --model passthrough
```

Send a message, then press Ctrl+D on an empty composer. To see the decision,
set `FAST_AGENT_SHUTDOWN_DEBUG_TRACE` to a local JSONL file. The
`shutdown.fast_exit` event reports `selected`, `blockers`, and `missing`.
No decision event means the hook was not armed (or the trace could not be written).
Use an updated `fast-agent` console script or `python -m fast_agent.cli`;
a previously installed launcher may still call the embedded entry point.

- `normal` (also unset or unknown): unchanged interpreter shutdown.
- `auto`: opt in for ordinary, session-backed interactive and one-shot runs.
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
such objects without the CLI knowing. Leave the switch unset if that matters.
Use per-command opt-in, not a global environment setting. Set `normal` or
unset the variable to compare or revert.
