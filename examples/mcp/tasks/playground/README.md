---
title: MCP Tasks Playground
emoji: ⚙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Interactive SEP-2663 MCP Tasks (2026-07-28) test server
---

# MCP Tasks Playground (SEP-2663 · 2026-07-28)

A standalone Streamable HTTP [MCP Tasks (SEP-2663)](https://modelcontextprotocol.io/seps/2663-tasks-extension) test server with isolated per-room sandboxes and a live browser control plane for testing:

- `io.modelcontextprotocol/tasks` capability negotiation (`-32021` `MissingRequiredClientCapability` enforcement on `tools/call`, `tasks/*`, and `subscriptions/listen` with `taskIds`)
- Flat `CreateTaskResult` (`resultType: "task"`, explicit `"ttlMs": null` preservation)
- `tasks/get`, `tasks/update`, `tasks/cancel` with HTTP `Mcp-Name` header validation (HTTP `400` + JSON-RPC `-32020` `HeaderMismatch`)
- Multi-round `input_required` flows (form elicitation, real out-of-band browser URL approval, client sampling, and multi-key partial updates) with strict response-type validation
- Cooperative cancellation, domain `isError: true` completion, JSON-RPC `failed` tasks, and TTL expiry (`-32602`)

## Endpoints & Security Scope

- **Browser dashboard:** `/` redirects to a newly minted high-entropy room at `/r/<room_id>`
- **Room-scoped MCP Streamable HTTP endpoint:** `/r/<room_id>/mcp`
- **Public fallback MCP endpoint:** `/mcp` — **shared, unauthenticated synthetic demo endpoint** (any user hitting `/mcp` shares the `public` room)
- **Health check:** `/health`

> **Synthetic Demo Notice:** Room URLs, `/mcp`, and `/r/<room_id>/approve/<elicitation_id>` approval pages are unauthenticated synthetic test controls designed for MCP client interoperability testing. Do not submit real credentials, production secrets, or sensitive data.

## Tools

- `run_job(name, steps, step_ms, mode, fail_mode, ttl_ms, poll_interval_ms)` — supports `auto`, `sync`, and `task` modes plus `none`, `tool_error`, and `rpc_error` outcomes.
- `deploy_release(service, environment, approval_mode, poll_interval_ms)` — exercises `form`, `url`, `sampling`, and `multi` MRTR `input_required` flows and enforces per-request client MRTR capabilities (`elicitation.form`, `elicitation.url`, `sampling`).
- `open_manual_task(title, poll_interval_ms, ttl_ms)` — opens a manual task driven interactively from the browser dashboard or room REST API.

## Run Locally

```bash
cd examples/mcp/tasks/playground
uvicorn app:app --host 0.0.0.0 --port 7860
```

Set `PUBLIC_BASE_URL` (or `SPACE_HOST` on Hugging Face Spaces) to control the trusted origin used for generated out-of-band approval URLs.
