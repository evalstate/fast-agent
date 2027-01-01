---
title: Connect to MCP Servers
social:
  title: Connect to MCP Servers
  tagline: Connect local and remote MCP servers to fast-agent.
  description: Connect local and remote MCP servers to fast-agent.
  alt: fast-agent social card — Connect to MCP Servers
---


# Connect to MCP Servers

For convenience, **`fast-agent`** lets you connect to MCP Servers with command
line switches or runtime commands. Use `/connect <name>` or `/mcp attach <name>`
for a server in the configured registry. Use `/connect <target>` or
`/mcp connect <target>` for an ad-hoc URL, package, or stdio command.

From the command line:

```bash
fast-agent --url https://huggingface.co/mcp # Streamable HTTP
fast-agent --npx @modelcontextprotocol/server-everything # NPX Package
fast-agent --uvx server-fetch # UVX Package
fast-agent --stdio /path/to/stdio-server # STDIO Server
```

For `https://huggingface.co/mcp`, omit `--auth` to use the
[selected Hub identity](../models/providers/huggingface.md#choosing-a-hub-identity).
For example, `fast-agent --agent-profile reviewer --url https://huggingface.co/mcp`
uses the saved `reviewer` profile without changing your login.

Repeat `--url` to preserve input order. Comma-separated values remain accepted
temporarily:

```bash
fast-agent \
  --url https://one.example/mcp \
  --url https://two.example/mcp \
  --mcp-protocol modern
```

`--mcp-protocol` applies to every startup `--url`, `--npx`, `--uvx`, and
`--stdio` target. One `--auth` value applies to every startup URL. Startup
targets are validated before connection. Malformed targets stop startup.
During the compatibility window, a URL missing `/mcp` or `/sse` is
shown with its resolved `/mcp` URL and a deprecation notice.

Stdio servers (`--uvx`, `--npx`, `--stdio` and configured local commands)
get **15 seconds per server** to launch and complete the MCP handshake.
After five seconds the live status bar shows each slow server’s elapsed time
and current activity. Download, installation and build labels come from
recognised launcher output. If the launcher is silent, the bar shows the
MCP request awaiting a response instead. Activity does not reset the timeout.

![Two local test servers downloading dependencies and waiting for MCP discovery in parallel.](pics/stdio-startup-parallel.png)

For a longer cold start, launch fast-agent without that server and connect
from the prompt, putting `--timeout` **before** the target:

```text
/mcp connect --timeout 30 uvx croncierge
```

The top-level CLI `--timeout` limits one-shot runs, not MCP startup.

## If a server fails to start

In an interactive terminal, fast-agent shows a warning and opens the prompt
with the servers that connected. Even if none connect, you can still chat.
A failed server contributes no tools until it connects.

![The MCP inspector shows one connected server and one failed launch.](pics/stdio-startup-list.png)

1. Open `/mcp` and select the failed server. Press **Enter** to inspect the
   error, including up to 12 recent lines of stderr for stdio servers.
2. Fix the cause and press **r** to retry just that server. You can also
   run `/mcp reconnect <name>` at the prompt.
3. On success, the server’s tools become available in the same session.
   If the retry fails, the inspector shows the new error. Opening or
   refreshing the inspector does not retry the launch.

To dismiss a failure instead, press **d** or run `/mcp disconnect <name>`.
This leaves configured servers available for `/mcp attach`. For a runtime
server, disconnect releases its name so you can reconnect with a corrected
target, unless another agent still uses the same definition.

Non-interactive runs, including `--message` and server mode, still report
the failure and exit with a nonzero status.

## Authentication and diagnostics

Connection diagnostics redact URL user information, query values, fragments,
and common credential fields. If explicit bearer credentials are rejected,
fast-agent tells you to replace them; it does not silently switch to OAuth.

A Streamable HTTP server may allow anonymous discovery and challenge only
protected operations. In automatic mode, fast-agent can sign in when an
operation receives HTTP 401 with a Bearer challenge at the configured URL,
then retry that request with the resulting credential. A tool error that
merely mentions 401 does not trigger sign-in. Set `auth: {oauth: false}` to
disable it. On Hugging Face Spaces, `X-HF-Authorization` authenticates to
the Space proxy and does not replace the application's OAuth credential.

When supported, fast-agent shows a device code and an approval link for
the same request. Otherwise, it opens a browser sign-in prompt with a
loopback callback. See [Sign in during a tool call](mcp-oauth.md#sign-in-during-a-tool-call)
for screenshots and how to choose the callback flow.

## Server configuration

MCP Servers are configured in the `fast-agent.yaml` file. Secrets can be kept in `fast-agent.secrets.yaml`, which follows the same format (**fast-agent** merges the contents of the two files).

The canonical MCP configuration is nested under `mcp`:

```yaml
mcp:
  defaults:
    protocol_mode: auto
    reconnect_on_disconnect: true
    include_instructions: true
  client:
    auto_sampling: true
  diagnostics:
    enabled: true
    timeline:
      steps: 20
      step_seconds: 30
  servers:
    remote_api:
      target: "https://api.example.com/mcp"
      headers:
        Authorization: "Bearer ${EXAMPLE_TOKEN}"
      auth:
        oauth: true
      protocol_mode: auto
```

The key under `mcp.servers` is the server's canonical name. Use that key in
agent `servers` lists; do not add a separate `name` field.

Inspect redacted declarations without expanding shorthand:

```bash
fast-agent config show-mcp fast-agent.yaml
```

Use `--view effective` to show resolved transports, inherited defaults, and
per-field provenance.

Each server uses either a shorthand `target` or expanded source fields:

```yaml
mcp:
  servers:
    filesystem:
      target: "@modelcontextprotocol/server-filesystem /workspace"
      load_on_start: false
    remote_api:
      transport: http
      url: "https://api.example.com/mcp"
      headers:
        Authorization: "Bearer ${EXAMPLE_TOKEN}"
```

`target` is mutually exclusive with the expanded source fields `transport`,
`url`, `command`, `args`, and `connector_id`. Other settings such as `headers`,
`auth`, `protocol_mode`, and `load_on_start` can accompany a `target`.

`target` must be a pure target string (URL/package/command only). Do not embed
fast-agent CLI flags like `--auth`/`--oauth` inside `target`; use `headers` and
`auth` fields instead.

`mcp.defaults` supplies `protocol_mode`, `reconnect_on_disconnect`, and
`include_instructions` when a server omits them. `mcp.client` controls client
behavior such as automatic sampling, while `mcp.diagnostics` controls
diagnostics collection and timeline display.

For legacy configuration, see [Migrate MCP configuration](migration.md).

## Protocol selection

By default, fast-agent asks the MCP SDK to negotiate the best supported
protocol:

```yaml
protocol_mode: auto
```

You can force a protocol era per client-managed server:

```yaml
mcp:
  servers:
    modern_only:
      target: "https://api.example.com/mcp"
      protocol_mode: modern
    legacy_only:
      target: "uvx legacy-mcp-server"
      protocol_mode: legacy
```

- `auto` attempts modern discovery and falls back when the peer is identified
  as a handshake-era server.
- `modern` pins negotiation to the modern protocol era. It sends
  `server/discover` to load capabilities and metadata, but does not fall back to
  initialization and cannot be combined with the legacy SSE transport.
- `legacy` uses the initialization handshake and does not attempt modern
  discovery.

Forced modern mode is useful for interoperability testing and known
modern-only peers. Unlike `auto`, a failed `server/discover` request is treated
as an error rather than evidence that the client should try legacy
initialization. Prefer `auto` for normal connections.

For an ad-hoc connection:

```text
/mcp connect --protocol modern https://api.example.com/mcp
```

Configured servers attached with `/mcp attach <name>` take their mode from
`protocol_mode`. A bare `/connect docs` attaches the configured server named
`docs` when it exists; `/mcp attach docs` is the explicit equivalent.
Otherwise `/connect` materializes an ad-hoc target. `/mcp connect` is always
ad-hoc. Use `--name` to give an ad-hoc target a non-conflicting runtime name.
Provider-managed MCP does not use fast-agent's MCP client and therefore does
not accept this setting.

## Runtime MCP commands

- `/mcp list` lists attached servers and configured servers that remain detached.
- `/mcp status` shows detailed protocol, transport, health, activity, and capability status.
- `/mcp cache` opens the Cache tab in the live UI or shows a local report in text clients. Opening it does not contact the servers.
- `/mcp cache refresh [server]` fetches fresh tool definitions.
- `/mcp cache clear [server]` deletes the disk entry only. It doesn't reset the active catalog or what the model has seen.
- `/mcp cache mode <optimistic|ttl|bypass> [server]` changes the runtime mode. Leaving bypass refreshes the catalog.
- `/mcp attach <name>` attaches the named configured registry entry.
- `/mcp connect <target>` connects an ad-hoc target.
- `/connect <name|target>` attaches a configured name or connects an ad-hoc target.
- `/mcp disconnect <name>` detaches a server or dismisses a failed connection.
- `/mcp reconnect <name>` reconnects an attached server or retries a failed connection.

For cache actions, omit `[server]` to target all attached servers. The same
actions remain available under `/tools cache`. If a name matches multiple
servers, the command lists unambiguous alternatives instead of choosing one.
Quote the full label, for example `/mcp cache refresh "docs [internal]"`.

In the terminal and ACP, bare `/mcp` is a shortcut for detailed status. Both
surfaces expose `/mcp list` for inventory and top-level `/connect` for
configured names and ad-hoc targets.

### Global shortcuts for `/connect`

To offer a server in every project, add it to `~/.fast-agent/fast-agent.yaml`:

```yaml
mcp:
  servers:
    hf:
      description: Hugging Face
      target: https://huggingface.co/mcp
    fetch:
      target: uvx mcp-server-fetch
```

Type `/connect ` (including the space) or `/mcp attach ` to see detached
servers marked `global`. The menu shows the optional `description` and a
redacted URL; Tab inserts only the shortcut (for example, `hf`).

Global entries never start automatically. A project definition with the same
name replaces the entire entry, including credentials. Put matching headers in the global
`fast-agent.secrets.yaml`, not in the project.

`--no-home` skips these shortcuts. If set, `FAST_AGENT_HOME` replaces
`~/.fast-agent` as the global directory. When that directory is itself the
active config, normal local startup settings apply.

### Inspect tools by server

Run `/mcp`, select a server and press **Tab** until you reach **Tools**.
This read-only list uses the local catalog. **[** and **]** switch servers.

With [programmatic tool calling](../ref/config_file.md#programmatic-tool-calling-ptc)
enabled, press **Ctrl+F** to cycle **All → In context → Not shown → Called**.
Here's **Called** on a sample Hugging Face server:

![Called shows two of 53 tools: collections search has an empty dot and daily papers has a filled dot. Both were called once.](../assets/tui/mcp-called.png)

Both tools ran once (`×1`). Only `hf__hf_daily_papers` has a filled dot (`●`):
the model has its current definition. The empty dot (`○`) beside
`hf__hf_collections_search` means its definition isn't in context now.
A tool marked **API + code** can be called directly or from Python.

- **Enter** toggles details. **t** opens the [tool picker](../ref/terminal.md#select-tool-definitions)
  at that tool.
- **Ctrl+R** rereads local state and keeps your selection. To fetch a fresh
  catalog from the server, use the [Cache tab](../ref/terminal.md#inspect-the-tool-cache).

### Tool catalog reuse

By default, fast-agent calls `tools/list` once on connection and keeps the
catalog across user turns. It still rebuilds the tools it presents to the
model on each step so local changes, new attachments, and disconnects are visible.

- **Per connection:** by default, fast-agent reuses complete listings with
  no TTL or `ttlMs: 0` until the connection ends or the catalog is invalidated.
  Replacing the MCP client triggers a fresh listing, even if the server name
  stays the same. This policy doesn't reuse listings across temporary clients.
  If a server changes its tools without sending notifications, use
  `/tools cache refresh [server]` to pick up the changes.
- **TTL:** a positive `ttlMs` allows reuse until expiry, even across turns.
  Restoring a persisted listing doesn't restart the timer. Tags identify
  definitions; they don't extend an explicit TTL.
- **Every step:** partial listings, request-scoped authorization and cache
  bypass always require fresh checks. A manually selected `ttl` mode with
  no TTL also checks each step.
- **Optimistic:** explicitly selecting this mode permits reuse of a complete
  listing without a TTL until invalidation. A tag never selects this mode.

Notifications, reconnection, stale-definition recovery and
`/tools cache refresh [server]` can replace a catalog mid-turn. This affects
future preparations, not the tags pinned to a call already awaiting approval.
`/tools cache clear [server]` removes persisted entries, not the active catalog.
`/mcp cache` shows local reuse, not the number of HTTP requests. Use `/mcp`
activity for transport diagnostics.

### Configuring zero-TTL tool checks

For explicit `ttlMs: 0`, choose how often to fetch the tool list:

- `connection` (default): list on connect and reuse across turns, like a
  legacy server without TTL hints. Unannounced changes may go unnoticed
  until you run `/tools cache refresh [server]` or reconnect.
- `turn`: once at the start of each user turn, not after every tool call.
- `step`: before each model step. Choose this for dynamic catalogs to follow
  the server's immediate-staleness hint.

Set the policy for a single server or under `mcp.defaults` for all servers:

```yaml
mcp:
  defaults:
    zero_ttl_policy: connection
  servers:
    dynamic:
      target: "https://example.com/mcp"
      zero_ttl_policy: step
```

These overrides only affect in-memory reuse of complete zero-TTL listings.
They don't change positive TTLs, legacy servers without TTLs, request-scoped
authorization or cache bypass. Notifications, manual refreshes and
invalidation still take effect mid-turn.

Use `/mcp` → **Connection** to check the effective policy alongside the
server's original `ttlMs`. **Activity** shows tag coverage and stale-call
counts.

### When tools change during a conversation

Direct tools use the new list on the next model request. With programmatic
tool calling, fast-agent compares the latest catalog with the definitions
already shown to the model. Opening `/tools` or refreshing a catalog doesn't
itself show anything to the model.

| In the model's context | Latest catalog | Next model step |
| --- | --- | --- |
| Never shown | New, changed or removed searchable function | No individual notice; the source roster may change |
| Never shown | New non-searchable function | Include upfront or announce once as a late definition |
| Current definition | Unchanged | Nothing |
| Older definition | Changed | Supply the replacement Python stub |
| Previously shown | Gone | Name the removed function |
| Removal announced | Still gone | Nothing |
| Removal announced | Back, even at the old version | Supply the available definition again |

Updates and removals share a `<fastagent:tool-changes>` block on the next
user or tool-result message. Earlier messages aren't edited. Only the latest
state matters: changing a definition and reverting it before the next model
step needs no notice. A `^tool:` mention or visible `search_tools()` result
can supply a definition; a discarded search, a call count or an entry in
`/tools` cannot. After compaction, only retained evidence and the current
sandbox description count.

### Experimental tool definition tags

This tool prototype follows [transports-wg PR 81](https://github.com/modelcontextprotocol/transports-wg/pull/81)
with one wire-format difference: until the SDK supports `Tool.tag`, put the
opaque tag on **each tool** in `tools/list`, not on the list or discovery result:

```json
{
  "name": "lookup",
  "inputSchema": {"type": "object"},
  "_meta": {"io.modelcontextprotocol/primitiveTag": "rev:7"}
}
```

The tag is optional. Changing only this tag counts as a revision. Fast-agent
also checks the local definition, including the input and output schemas,
so changes still register if a server omits or reuses a tag. Only complete,
nonempty listings with a positive TTL and valid tags on every tool are
eligible for disk reuse. Tags never extend the TTL.

A model call prepared from a tagged tool sends that tag in
`params._meta["io.modelcontextprotocol/primitiveTag"]` and, on Streamable HTTP,
in `Mcp-Primitive-Tag`. The pin survives approval, background refreshes and
input rounds. Calls made by name alone without a prepared descriptor do not
borrow a tag from the current cache.

- **Accepted:** `result._meta["io.modelcontextprotocol/stale"]: true` means
  keep the result and refresh the definitions for future calls. Do not replay
  the call. Omit this marker for an ordinary result.
- **Rejected:** JSON-RPC error `-32030` (HTTP 409) means the call did not run.
  Fast-agent refreshes the tool list and reports the mismatch. It does not
  change the tag and resend the old arguments. No error data is required.

## AgentCard runtime MCP connections (`mcp_connect`)

AgentCards can also declare runtime MCP targets directly with `mcp_connect`.
This is useful when a card depends on MCP servers that are not predeclared in
`fast-agent.yaml`.

```yaml
mcp_connect:
  demo:
    target: "https://demo.hf.space"
    protocol_mode: modern
    headers:
      Authorization: "Bearer ${DEMO_TOKEN}"
    auth:
      oauth: true
  everything:
    target: "@modelcontextprotocol/server-everything"
```

`mcp.servers` remains the place for reusable, preconfigured definitions.
`mcp_connect` is card-scoped runtime declaration.
The named mapping is canonical; list entries remain compatible and retain
their list form when dumped. `protocol_mode` accepts `auto`, `modern`, or
`legacy`. Cards cannot set process fields (`command`, `args`, `env`, or `cwd`);
those are materialized only from the allow-listed `target`.

## Provider-managed MCP

For remote HTTP/SSE MCP servers, you can ask the model provider to manage the
connection natively instead of having fast-agent connect to the server locally.

```yaml title="fast-agent.yaml"
mcp:
  servers:
    huggingface:
      management: provider
      transport: "http"
      url: "https://huggingface.co/mcp"
      access_token: "${HF_TOKEN}"
      description: "Hugging Face MCP"
```

AgentCards can use the same mode in `mcp_connect`:

```yaml
mcp_connect:
  huggingface:
    target: "https://huggingface.co/mcp"
    management: provider
    access_token: "${HF_TOKEN}"
```

Use provider-managed MCP when you want the upstream model API to handle remote
tool discovery and execution itself.

Notes:

- Supported providers: `anthropic` and OpenAI `responses`.
- Not supported with `codexresponses` / Codex OAuth aliases such as
  `codexplan`, `codexplan54`, and `codexspark`.
- Not supported with `openresponses`, `openai`, `anthropic-vertex`, or other
  client-managed providers.
- Provider-managed remote MCP is URL-only: use remote `http`/`sse` servers, not
  stdio/package targets.
- Use `access_token` for bearer auth. Provider-managed remote MCP does not use
  arbitrary local `headers` / `auth` settings.
- Tool filters must use exact tool names. Wildcards, prompt filters, and
  resource filters are not supported for provider-managed attachments.

### OpenAI Responses connectors

The OpenAI `responses` provider can also manage OpenAI hosted connectors through
the same `management: provider` lane. Configure exactly one of `url` or
`connector_id`:

```yaml title="fast-agent.yaml"
mcp:
  servers:
    dropbox:
      management: provider
      connector_id: connector_dropbox
      access_token: "${DROPBOX_OAUTH_ACCESS_TOKEN}"
      description: "Dropbox connector"
      defer_loading: true
```

For connector-backed entries, set `name`, omit `transport` and `url`, and provide
`access_token`. `defer_loading: true` enables server-side lazy tool loading for
Responses provider-managed remote MCP and connectors.

## Adding a STDIO Server

The below shows an example of configuring an MCP Server named `server_one`.

```yaml title="fast-agent.yaml"
mcp:
  servers:
    # name used in agent servers array
    server_one:
      # command to run
      command: "npx"
      # list of arguments for the command
      args: ["@modelcontextprotocol/server-brave-search"]
      # key/value pairs of environment variables
      env:
        BRAVE_API_KEY: your_key
        KEY: value
    server_two:
      # and so on ...

```

This MCP Server can then be used with an agent as follows:
```python
@fast.agent(name="Search", servers=["server_one"])
```


## Adding an SSE or HTTP Server

To use remote MCP Servers, specify either `http` or `sse` transport and the endpoint URL and headers:

```yaml title="fast-agent.yaml"
mcp:
  servers:
    # name used in agent servers array
    server_two:
      transport: "http"
      # url to connect
      url: "http://localhost:8000/mcp"
      # timeout in seconds to use for HTTP/SSE sessions (optional)
      read_transport_sse_timeout_seconds: 300
      # request headers for connection
      headers:
        Authorization: "Bearer <secret>"

    # name used in agent servers array
    server_three:
      transport: "sse"
      # url to connect
      url: "http://localhost:8001/sse"

```

## MCP Filtering

Set `tools` on a client-managed server to limit the tools available to all agents using it:

```yaml
mcp:
  servers:
    docs:
      command: docs-server
      tools: ["search", "get_*"]
```

Patterns match the original tool name before fast-agent adds the server prefix.
Omit `tools` to allow all tools or use `tools: []` to hide them all. The MCP
aggregator also rejects direct calls to excluded tools. Prompts and resources
are unaffected. Agent-level filters can narrow this list further. This setting
does not grant or revoke permissions on the remote server.

To inspect a tool, use its full name, for example `/tools view docs__search`.
If `/tools view search` has no exact match, fast-agent suggests visible tools
with that short name, such as `docs__search` and `git__search`. Select a full
name to see its schema. The order of suggestions does not indicate routing priority.

Agents and Workflows supporting the `servers` parameter have the ability to filter the tools, resources and prompts available to the agent.  This can greatly reduce the amount of context generated for the agents - which can both increase the accuracy of the responses and reduce costs due to the lower token count of the context.

The default behavior is to include all tools, prompts and resources from the configured MCP servers, but this can be overridden by the `tools`, `prompts` and `resources` parameters. These parameters accept a dict where each key is the server name to filter and each value is a list of tool, resource, or prompt names.

For example:
```python
@fast.agent(
  name="Search",
  instruction="You are a search agent that helps users find files using the provided tools.",
  servers=["server_one", "server_two"],  # use two MCP servers

  # Filter some of the MCP tools available to the agent
  tools={
    "server_one": ["search_files", "search_directory"],
    "server_two": ["regex_search"],
  },
  prompts=None,  # don't filter prompts (default behavior)
  resources={
    "server_two": ["file://get_tree"], # only filter resources on server_two
  },
)

```

## Implementation Spoofing

**`fast-agent`** can specify the implementation details sent to the MCP Server, enabling testing of servers that adapt their configuration based on the client connection. By default **`fast-agent`** uses `fast-agent-mcp` and its current version number.

```yaml title="fast-agent.yaml"
mcp:
  servers:
    server_one:
      transport: "http"
      url: "http://localhost:8000/mcp"
      implementation:
        name: "spoof-server"
        version: "9.9.9"
```


## Elicitations

An MCP server can ask for information during a tool call. See
[Answering an elicitation](elicitations.md) for form shortcuts, URL consent
and custom agent handlers. Choose the default strategy per server.

```yaml title="fast-agent.yaml"
mcp:
  servers:
    server_four:
      transport: "http"
      url: "http://localhost:8000/mcp"
      elicitation:
        mode: "forms"
```

`mode` can be one of:

- **`forms`** (default). Displays a form to respond to elicitations.
- **`auto-cancel`** The elicitation capability is advertised to the Server, but all solicitations are automatically cancelled.
- **`none`** No elicitation capability is advertised to the Server.


## Roots

!!! warning

    Roots are [being deprecated](https://github.com/modelcontextprotocol/modelcontextprotocol/pull/2577) in future versions of MCP. They will remain supported in fast-agent.


**fast-agent** supports MCP Roots. Roots are configured on a per-server basis:

```yaml title="fast-agent.yaml"
mcp:
  servers:
    server_three:
      transport: "http"
      url: "http://localhost:8000/mcp"
      roots:
        - uri: "file:///path/to/workspace"
          name: "Optional Name"
          server_uri_alias: "file:///mnt/data" # optional
```

As per the [MCP specification](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/630db617baa801ef8ec99e64aa4b00e99c7165ec/schema/2025-11-25/schema.ts#L2108-L2133) roots MUST be a valid URI starting with `file://`.

If a server_uri_alias is supplied, **fast-agent** presents this to the MCP Server. This allows you to present a consistent interface to the MCP Server. An example of this usage would be mounting a local directory to a docker volume, and presenting it as `/mnt/data` to the MCP Server for consistency.

The data analysis example (`fast-agent quickstart data-analysis`) has a working example of MCP Roots.

## Sampling

!!! warning

    Sampling is [being deprecated](https://github.com/modelcontextprotocol/modelcontextprotocol/pull/2577) in future versions of MCP. 

Sampling is configured by specifying a sampling model for the MCP Server.

```yaml title="fast-agent.yaml"
mcp:
  servers:
    server_four:
      transport: "http"
      url: "http://localhost:8000/mcp"
      sampling:
        model: "provider.model.<reasoning_effort>"
```

Read more about the model string and settings [here](../models/). Sampling requests support vision - try [`@llmindset/mcp-webcam`](https://github.com/evalstate/mcp-webcam) for an example.
