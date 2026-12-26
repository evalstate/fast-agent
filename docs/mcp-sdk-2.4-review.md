# MCP Python SDK 2.4.0 review — 20 December 2026

[Release notes](https://github.com/modelcontextprotocol/python-sdk/releases/tag/v2.4.0)
· [diff from 2.3.0](https://github.com/modelcontextprotocol/python-sdk/compare/v2.3.0...v2.4.0)
· [SDK Skills API](https://py.sdk.modelcontextprotocol.io/advanced/skills/)

Pin `mcp[skills]` and `mcp-types` together. The extra requires PyYAML, already
pinned by fast-agent; no new runtime distribution is needed. The SDK now
requires Python 3.11+ and supports 3.15, within fast-agent's 3.12–3.15 range.

## [2.4.1 patch](https://github.com/modelcontextprotocol/python-sdk/compare/v2.4.0...v2.4.1) — 26 December 2026

- `ElicitResult` now limits each multi-select field to 1,000 strings. Let the
  SDK enforce this at submission; decline invalid responses rather than silently
  truncating a user's choices.
- SDK servers now bound JSON nesting on modern Streamable HTTP, recover request
  IDs on parse errors where possible, and limit messages formatted by the SDK
  logging helper to 4,096 characters. These are not global fast-agent log limits.
- No client routing changes. The [Events header workaround](update-exceptions.md#mcp)
  remains necessary.

## What to use for Skills (SEP-2640, provisional)

| SDK surface | Decision |
| --- | --- |
| `SkillsClientExtension` | Register on MCP connections for capability advertisement. Check both Skills and Resources before exposing a registry; require literal `directoryRead: true` for directory reads. |
| `Method` and SDK request params | Use `Client.request` for one page at a time. Retain `resultType: complete` and strict JSON integer sizes: SDK 2.4's results omit `result_type` and its resource model coerces `true`, `"1"` and `1.0` to `1`. |
| `Skill` | Validate each structurally parsed entry before use, including name/URI agreement, description length, traversal, digests, duplicates and root membership. Keep host rules for non-file URIs, portable paths, Unicode/case collisions, reserved sidecars and budgets. |
| `verify_file` | Verify the original root bytes and YAML 1.2 frontmatter for runtime and installation. Retain local byte checks for companions: `verify_file` rebuilds its entire path index per invocation. Never relax dynamic-skill policy or infer trust from matching hashes. |
| `Skills`, `SkillCatalog`, `SkillDefinition` | Use the real SDK server in the [interoperability test](../tests/integration/mcp_2026/test_sdk_skills.py). Serving user skills would require an explicit allowlist and a separate export policy; do not publish discovered skills automatically. |

The high-level `SkillsClient` isn't a drop-in replacement. Its `list_skills`
fetches up to 100 pages and keeps the first entry for a URI repeated across
pages. fast-agent drops ambiguous URIs, retains completed pages on a later
transport error, distinguishes omitted TTL from explicit zero, and bounds
the scan by 1,000 pages, 10,000 entries and 512 KiB of URI/frontmatter data.
The SDK's `read_file` bypasses the cache and accepts one matching item among
other contents. fast-agent requires exactly one item, pins active revisions,
and refreshes on drift. Managed copies still strip permission-widening fields,
record provenance and use staged installation.

## Client and server changes

- Public `NotificationFilter` replaces private session interception for Events
  and Tasks. Keep explicit cache configuration. The public request API still
  cannot supply the ID needed to route push events before an RPC returns.
  See [remaining SDK exceptions](update-exceptions.md#mcp).
- Use `SessionNotFoundError` for legacy session loss, not error text.
  Classify `RequestTimeoutError` and `ConnectionClosedError` separately from
  protocol errors. An interrupted tool call may have run; don't enable
  `keep_open_on_network_error` as an automatic replay policy.
- SDK 2.4 correlates POST errors even for HTTP 200 with `id: null`. Modern
  handlers can now return JSON-RPC errors over HTTP 200. Stateless GET returns
  405; unexpected server exceptions are masked. SDK `MCPServer` also emits
  more compact JSON and schemas, and validates Host and Origin more strictly.
  FastMCP is a separate server layer; don't assume all its output changes too.
- The SDK improves large stdio frames, fail-fast collection validation and
  cancellation cleanup. Keep tool-result validation and SSE size limits enabled.
  Revisit per-server SSE limits and explicit elicitation modes if needed.
- The new `mcp.client.oauth` offers `BrowserAuth`, `OAuthApp`,
  `ClientCredentialsAuth` and `BearerAuth`. The existing `OAuthClientProvider`
  is deprecated. Use the SDK's issuer/client binding checks now; migrating the
  full flow still needs callback paste, cancellation, noninteractive operation,
  parent-resource discovery, token-store compatibility and scope step-up tests.

## What an import measurement means

On Python 3.15 with SDK 2.4, a fresh, headless Workbench mount **without an
agent MCP runtime** went from 70 `mcp.server`, 22 `starlette` and 20 `uvicorn`
modules to zero. The runner only needs a task-detach context, not the task
manager. Idle inventory and shell inspection no longer import the agent
hierarchy to rule it out. Credential lookup also avoids importing the serve
harness just to normalize a provider name.

This is not a claim that `fast-agent go` is server-free. Loading real agent
tools or the MCP client still imports `mcp`. Its `__init__.py` imports server
sessions and stdio; the client also imports the in-memory server transport.
Even `mcp.extensions.skills.types` traverses that package initializer. Prefer
`mcp_types` for UI data and defer SDK operations to MCP boundaries. Further
separation needs lazy SDK exports and a lazy in-memory transport upstream,
not `sys.modules` stubs. The regression test is
[an actual idle mount in a clean interpreter](../tests/unit/fast_agent/ui/live/test_live_startup_imports.py).
