---
social:
  title: Connect with OAuth (MCP)
  tagline: Authenticate MCP servers with OAuth and store tokens securely.
  description: Authenticate MCP servers with OAuth and store tokens securely.
  alt: fast-agent social card — MCP OAuth
---

# Connect with OAuth (MCP)

A remote MCP server can require sign-in **at connection time** or let you
start anonymously and ask only when you use a protected tool. The second
pattern is called **step-up authentication**. Both use the same approval UI.
You don't need to paste a token into chat.

## Sign in during a tool call

[HF Gist](https://github.com/huggingface/hf-gist) is an independent MCP server
that lets anyone read a shared report but requires sign-in to publish.
With a server that supports step-up, connect without credentials:

```bash
fast-agent go --url https://evalstate-hf-gist.hf.space/mcp
```

Ask to read a shared report, then ask to list your own gists or publish a
report. On the first protected call, the server responds with an HTTP 401
Bearer challenge **before** performing the operation. fast-agent pauses that
request for sign-in. A tool result containing the text “401” is not a challenge.

![The publish tool pauses. The terminal shows an approval link, a short code and the manual entry address.](pics/oauth-device.png)

**Choose one way to approve the same request:**

- **Open the approval link** in your browser, or press **Ctrl+Y** in the live
  terminal to copy it. On HF Gist the link fills in the code for you.
- **Use another device** by visiting the displayed verification address and
  typing the short code. Press **Ctrl+K** or drag across the code to copy it.
  No port forwarding or callback URL is needed.

Check the site, account, permissions and **matching code** before approving,
even when the link fills it in. Never approve a code someone else sent you.
Press **Esc** to cancel. Cancelling, denying or letting a code expire does not
start a second login.

<img src="pics/oauth-consent.png" width="340" alt="HF Gist displays the metadata host fast-agent.ai, the matching code, and the requested gist permissions.">

After approval, fast-agent retries the challenged request with the new
credential. **Don't submit the tool call again.** Here the original publish
returned revision 1:

![The same publish call completes with one new gist at revision 1.](pics/oauth-resumed.png)

These screenshots use a local test server and a simulated account. Use the
address in **your** terminal, not the `localhost` address in the screenshots.
A phone must be able to reach the verification site.

If you prefer to sign in before using any tools, HF Gist also supports:

```bash
fast-agent go --url 'https://evalstate-hf-gist.hf.space/mcp?auth=required'
```

`?auth=required` is an **HF Gist option**, not an MCP convention. It changes
when authentication is required, not how you approve it. In both cases the
live terminal reports `blocked` with `kind=auth` over
[OSC 7501](../ref/terminal.md#terminal-program-status-osc-7501), so Herdr
can show **Needs you** until you respond.

## How the client is registered

A [Client ID Metadata Document (CIMD)](https://fast-agent.ai/oauth/client-v3.json)
lets a server use the document’s HTTPS URL as the client ID. When the server
advertises CIMD support, fast-agent can use this ID for **both device approval
and browser sign-in**, without calling `/register`. The server fetches the
document. A public client ID is not a secret or proof of who is running the app.

By default, servers without CIMD can still use dynamic client registration.
If you supply your own document, include `urn:ietf:params:oauth:grant-type:device_code`
in `grant_types` to allow device approval and `authorization_code` with your
loopback callback in `redirect_uris` for browser sign-in.

## Browser callback instead

fast-agent prefers [device authorization (RFC 8628)](https://www.rfc-editor.org/rfc/rfc8628)
for public clients when the device and token endpoints share the MCP server’s
HTTPS origin (or loopback for development). If device setup is unavailable,
fast-agent uses a browser callback with PKCE. Integrations that can only show
a link use PKCE too. Once a device code is shown, declining or cancelling
does not switch to another sign-in method.

To choose the callback flow for a single run:

```bash
FAST_AGENT_MCP_DEVICE_CODE=0 fast-agent go --url https://example.org/mcp
```

![Browser callback prompt with a sign-in link and optional callback paste field.](pics/oauth-browser.png)

Open the sign-in link. The browser normally returns to a listener on the
machine running fast-agent. If the browser is on a different machine and
cannot reach the listener, copy the final callback URL from the address bar
and paste it **only into the terminal's callback field**, not into chat.

## Requirements

- A fast-agent build with MCP OAuth support. Older clients may only support sign-in during connection.
- OS Keyring support for persistence (e.g. WinVaultKeyring, macOS Keyring, Secret Service Keyring)


```bash title="Install keyring on Ubuntu"
sudo apt-get install gnome-keyring seahorse
```

## Server, endpoint, and OAuth resource

- A **server** is the configured name under `mcp.servers`, such as `myserver`.
- Its **endpoint** is the exact HTTP or SSE URL fast-agent connects to.
- Its **OAuth resource** is the normalized URL used to locate a stored credential.
- The resource is derived by removing a trailing `/mcp` or `/sse` and ignoring
  query/fragment components.
- Multiple configured server names can share one OAuth resource and credential.
- Renaming a configured server does not move its credential; changing its endpoint can.

## Minimal Config

OAuth is on by default for HTTP/SSE servers. Per‑server configuration:

```
mcp:
  servers:
    myserver:
      transport: http                    # (optional, defaults to http) or sse
      url: http://localhost:8001/mcp     # use /sse for SSE
      auth:
        oauth: true                      # default true
        device_code: true                # false to use a browser callback instead
        persist: keyring                 # default keyring; use memory to disable persistence
        redirect_port: 3030              # default 3030
        redirect_path: /callback         # default /callback
        # scope: "user"                  # optional (server defaults used if omitted)
        # client_metadata_url: "https://example.com/client.json"
```

Notes:

- `FAST_AGENT_MCP_DEVICE_CODE=0` (callback) or `1` (prefer device) overrides `auth.device_code` for the process.
- Scope is omitted by default. If a server requires a specific scope, set `auth.scope` (string or list).
- Use `auth.client_metadata_url` when a server supports Client ID Metadata Document (CIMD)
  registration and requires a URL-based client ID. The URL must be HTTPS and include a non-root path.
- STDIO servers do not use OAuth. They remain visible in `auth mcp list` with
  authentication shown as `not-applicable`.

## Keychain Persistence

- Default: tokens go to your OS keychain (macOS Keychain, Windows Credential Manager, Linux Secret Service/KWallet).
- If a keychain backend is not available, tokens are kept in memory for the session (no disk writes).
- Proactive `auth mcp login` requires a writable keychain because an in-memory
  credential would disappear as soon as that command exits. Servers configured
  with `auth.persist: memory` authenticate only in the process that connects.
- Credentials saved by earlier versions are reused if they still belong to the server's
  authorization server. Some older ones can't be refreshed, so you may need to sign in
  again when they expire.
- Linux: ensure a Secret Service (gnome‑keyring) or KWallet is installed and running if you want persistence.

## CLI Quick Reference

- Combined provider and MCP overview:
  - `fast-agent auth`
  - `fast-agent auth --json`

- List configured MCP servers and effective auth modes:
  - `fast-agent auth mcp list`
  - `fast-agent auth mcp list --json`
  - `fast-agent auth mcp show myserver`

- List indexed local MCP OAuth credentials, including orphaned resources:
  - `fast-agent auth mcp credentials`
  - `fast-agent auth mcp credentials --json`

- Proactive login:
  - Configured server: `fast-agent auth mcp login myserver`
  - Exact ad-hoc HTTP endpoint:
    `fast-agent auth mcp login --endpoint https://example.com/custom/mcp`
  - Exact ad-hoc SSE endpoint:
    `fast-agent auth mcp login --endpoint https://example.com/events --transport sse`
  - Login waits up to five minutes by default. Use `--timeout <seconds>` when
    the authorization flow or server initialization needs longer.

- Forget local OAuth tokens and client registration:
  - Configured server: `fast-agent auth mcp forget myserver`
  - OAuth resource:
    `fast-agent auth mcp forget --resource https://example.com`
  - All indexed MCP credentials:
    `fast-agent auth mcp forget --all --yes`

Positional MCP values always mean configured server names. Ad-hoc endpoints are
accepted only through `--endpoint`, and fast-agent uses the supplied URL exactly.
It does not append `/mcp` or `/sse`.

- Check full app config (includes server OAuth flags and token presence):
  - `fast-agent check`

`fast-agent go`, `fast-agent serve`, and `fast-agent acp` also accept
`--client-metadata-url` for ad hoc URL-based server connections. The
`FAST_AGENT_OAUTH_CLIENT_METADATA_URL` environment variable can set a process-wide default; set it
to an empty value to disable the built-in default.

## Typical Workflows

- Connect normally; authenticate on demand
  - `fast-agent --url "https://huggingface.co/mcp?login"`
  - Follow the prompt for the authorization method the server supports.

- Proactive login (no agent session needed)
  - `fast-agent auth mcp login myserver`
  - Or use an exact ad-hoc endpoint:
    `fast-agent auth mcp login --endpoint https://example-server.modelcontextprotocol.io/mcp`
  - Complete the link flow once; tokens will be reused next time.

- Inspect and forget a stored credential
  - `fast-agent auth mcp show myserver`
  - `fast-agent auth mcp credentials`
  - `fast-agent auth mcp forget myserver`

When multiple configured servers share one OAuth resource, `forget` lists every
affected server before asking for confirmation. It removes only local tokens and
client registration; server configuration and runtime connections are unchanged.

Before 0.10, a client registration created without a completed token was not
indexed. fast-agent backfills those records when the resource is still
configured. If the server was also removed, use `forget --resource <exact-url>`
when the resource URL is known; generic OS keyring APIs cannot enumerate an
unindexed historical username.

## Troubleshooting

- Immediate 401 with no link
  - Ensure you are running the updated CLI (editable install or latest tool).
  - Some servers require explicit scope; add `auth.scope` to that server in `fast-agent.yaml`.

- Link opens but no callback received
  - Confirm the displayed callback URL (typically `http://127.0.0.1:3030/callback`) is reachable (firewall/port in use).
  - If blocked, paste the returned callback URL when prompted in the terminal.

- Keychain not persisting tokens (Linux)
  - Install and run a Secret Service (gnome‑keyring) or KWallet.
  - Otherwise, tokens are in-memory only.

- Authorization header conflicts
  - An explicit `Authorization` header takes precedence in automatic mode. Remove it if you want interactive login. On Hugging Face Spaces, `X-HF-Authorization` authenticates to the Space proxy, not the MCP application.

- STDIO shows `not-applicable`
  - Expected; the server remains visible for configuration completeness, but
    STDIO transport does not use OAuth.

## Hosting fast-agent MCP on Hugging Face

For the full hosted-server guide, see
[Host MCP Servers on Hugging Face Spaces](huggingface-spaces.md).

When deploying `fast-agent serve --transport http` on Hugging Face infrastructure, set
`FAST_AGENT_SERVE_OAUTH=huggingface` to require Hugging Face bearer
authentication for HTTP MCP requests. The server accepts `Authorization: Bearer
<token>` and, when the ingress forwards it, `X-HF-Authorization: Bearer <token>`.
Both forms are validated against Hugging Face before MCP initialization,
`tools/list`, or `tools/call` can reach fast-agent tools.

Validated request tokens are stored in fast-agent request context while the tool
call runs. Hugging Face provider calls and MCP servers configured with
`auth.forward: huggingface` can then use the caller's token. If you leave
`FAST_AGENT_SERVE_OAUTH` unset, inbound HTTP requests are not gated by
fast-agent; any `HF_TOKEN` in the Space environment is treated as the server's
own credential. Use that mode only for trusted/private deployments or with
least-privilege service tokens.
