# Unreleased

## See what’s holding up an MCP server

Local stdio servers now get **15 seconds** to start, up from 10. This gives
`uvx` and `npx` more time on a cold start and lets the MCP SDK try legacy
initialization if its 10-second discovery probe times out.

After five seconds, the live status bar shows each slow server’s name,
activity and elapsed time. You can keep typing while servers connect.
On smaller terminals, the bar shortens the labels and counts any servers
that don’t fit.

![Two servers starting in parallel: croncierge is downloading dependencies while notes waits for MCP discovery.](docs/mcp/pics/stdio-startup-parallel.png)

When a server finishes, its entry disappears. Here, only `notes` is still
waiting for a response to the legacy handshake.

![The status bar now shows only notes trying legacy initialization.](docs/mcp/pics/stdio-startup-fallback.png)

For a longer cold start, use `/mcp connect --timeout 30 uvx croncierge`
in a running session.

## Keep working when an MCP server fails

Interactive fast-agent now opens the prompt even if **every MCP server fails
to start**. Servers that connected stay available. In this example, `notes`
is ready to use and the warning for `concierge` names the missing Python
module instead of just saying “Connection closed.”

![A working prompt with notes connected and a warning that concierge failed because pkg_resources is missing.](docs/mcp/pics/stdio-startup-failure.png)

Open `/mcp` and select the [failed server](docs/mcp/pics/stdio-startup-list.png).
Press **Enter** to inspect the error, including recent stderr from local servers.

![The concierge connection view shows the original traceback and the r retry shortcut.](docs/mcp/pics/stdio-startup-details.png)

After fixing the problem, press **r** in the list or detail view, or run
`/mcp reconnect concierge` at the prompt. A successful retry makes the server’s
tools available immediately. If it fails again, `/mcp` shows the new error.
To dismiss the failure instead, press **d** or run `/mcp disconnect concierge`.

Malformed startup targets still stop startup. One-shot commands and server
mode still fail if a required MCP server cannot start.

_Screenshots use local test servers and simulated package output from the
[workbench](../tests/unit/fast_agent/ui/live/test_startup_workbench_lifecycle.py)
and [terminal](../tests/unit/fast_agent/ui/live/test_startup_workbench_pty.py) tests._
