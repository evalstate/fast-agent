# MCP Apps in a browser from fast-agent

Run one MCP tool and open the URL from the terminal. The counter shows the
original tool arguments and result. Clicking **Increment Counter (+1)** calls
an app-only tool through fast-agent's existing stdio MCP connection. Reload
replays the initial result; the next increment continues from the server's
current count, with the same session ID and one initial call.

From the fast-agent checkout (requires Node.js 20+ and `uv`):

```sh
cd examples/mcp_apps_browser/web
npm ci
npm run build
cd ../../..
uv run examples/mcp_apps_browser/demo.py
```

Open the printed `Open in browser` URL; press Ctrl+C in the terminal to stop.
No model credentials, Herdr changes, or browser extension required. It binds
two free IPv4 loopback ports by default; set `--host-port` and `--sandbox-port`
if you need predictable ports.

The browser host uses Ext Apps' `AppBridge`. A proxy on a second loopback origin
relays messages to the MCP resource in an opaque, script-only iframe. The host
checks the proxy's origin and window on readiness; the SDK transport then
checks its window. The proxy checks source and origin in both directions.
CSP blocks app network requests. The one callback requires the host Origin
and a per-run token, and can only increment this counter by one.

This example intentionally serves one bundled, stateful MCP App. It is not
a generic MCP proxy, does not advertise app capabilities to arbitrary MCP
servers (the demo server always provides its app metadata), and does not embed
a browser in Herdr. Both loopback origins must be reachable from the browser,
including when crossing a WSL or remote machine boundary.

Run the HTTP/MCP smoke test after building the web bundles:

```sh
uv run examples/mcp_apps_browser/smoke_test.py
```
