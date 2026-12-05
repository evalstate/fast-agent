---
title: MCP Tasks Test Lab
emoji: ⚙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Interactive SEP-2663 MCP Tasks (2026-07-28) Test Lab
---

# MCP Tasks Test Lab (SEP-2663 · 2026-07-28)

A standalone Streamable HTTP [MCP Tasks (SEP-2663)](https://modelcontextprotocol.io/seps/2663-tasks-extension) test server with isolated per-room sandboxes and a live browser control plane designed as a companion to the [MCP Events Test Lab](https://mcp-events.fast-agent.ai).

## What You Can Test

- **3-Channel Live Signal Monitor (`TASK` / `INPUT` / `POLL`):** real-time oscilloscope showing task lifecycle transitions, `input_required` carrier & MRTR exchanges, and `tasks/get` client polls (including fault notches on errors/cancellations).
- **Capability Negotiation (`io.modelcontextprotocol/tasks`):** `-32021` `MissingRequiredClientCapability` enforcement on `tools/call`, `tasks/*`, and `subscriptions/listen` with `taskIds`.
- **Flat Wire Contracts:** `CreateTaskResult` (`resultType: "task"`, explicit `"ttlMs": null` preservation) and `GetTaskResult` across all 5 statuses (`working`, `input_required`, `completed`, `failed`, `cancelled`).
- **Routing Header Validation:** `tasks/get`, `tasks/update`, and `tasks/cancel` enforce HTTP `Mcp-Name` header parity (HTTP `400` + JSON-RPC `-32020` `HeaderMismatch`).
- **Multi-Round `input_required` Flows:** form elicitation, real out-of-band browser URL approval, client sampling, and multi-key partial updates with strict response-type validation.
- **Room-Level Async Tasks Toggle & `pollIntervalMs` Control:** toggle `asyncTasksEnabled` via the dashboard or `POST /r/<room_id>/api/config` to test synchronous `run_job(mode="auto")` fallback (`resultType: "complete"`) vs async task creation, and tune live `pollIntervalMs` cadence on active tasks.
- **Client Identity Labeling:** displays MCP `clientInfo` (`name` + `version`) on every task and wire RPC log entry; append `?client=<label>` to `/r/<room_id>/mcp` to distinguish multiple connected clients in the same room.
- **Guided Scenarios & `/tasks` TUI Commands:** one-click copyable prompts for detach/wake, deployment approval, manual state-machine control, and parallel tasks alongside `/tasks`, `/tasks status`, `/tasks input`, and `/tasks cancel`.

## Endpoints & Security Scope

- **Browser dashboard:** `/` and `/new` redirect (`302`, `Cache-Control: no-store`) to a newly minted readable high-entropy room at `/r/<room_id>`
- **Room-scoped MCP Streamable HTTP endpoint:** `/r/<room_id>/mcp` (optional `?client=<label>`)
- **Room config API:** `POST /r/<room_id>/api/config` (`asyncTasksEnabled`, `pollIntervalMs`)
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
