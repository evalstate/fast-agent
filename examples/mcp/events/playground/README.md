---
title: MCP Events Test Lab
emoji: 🔔
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Interactive SEP-3415 MCP Events (poll and push) test server
---

# MCP Events Test Lab (SEP-3415)

A standalone Streamable HTTP [MCP Events (SEP-3415)](https://github.com/modelcontextprotocol/modelcontextprotocol) test server with isolated per-room sandboxes and a browser control plane for triggering events, gaps (`truncated`), revocations (`Forbidden`), and session `--resume` replay.

- **Browser dashboard:** `/` redirects to an isolated room at `/r/<room_id>`
- **Room-scoped MCP Streamable HTTP endpoint:** `/r/<room_id>/mcp`
- **Public fallback MCP endpoint:** `/mcp`

Each room keeps its own streams, delivery/poll logs, revocations, `push_enabled` and `poll_enabled` states, `heartbeatMs`, and `nextPollMs` setting, and expires after 4 hours of inactivity.

## Server Delivery Controls

- **Hero 3-Channel Signal Monitor (`Emit` / `Push` / `Poll`):** full-width live oscilloscope traces with phosphor glow and live signal ticker for emitted events (blue), push stream opens/deliveries/heartbeats (cyan), and `events/poll` requests (emerald).
- **Explicit Server Delivery Controls (`Push` & `Poll` lanes):** separate `Push delivery` (`events/stream`, `POST /config` `push_enabled`, `Stream heartbeat (heartbeatMs)`, `Drop push streams`) and `Poll delivery` (`events/poll`, `POST /config` `poll_enabled`, `Poll interval (nextPollMs)`) lanes control what the room advertises in `events/list` and enforces per request. Disabling either mode rejects requests on that transport with `-32026` (`EVENTS_UNSUPPORTED`), causing active subscriptions on that mode to terminate cleanly after refreshing `events/list`.
- **Active Subscribers via MCP `clientInfo`:** displays both live `PUSH` streams (with per-stream `Drop`) and active `POLL` subscribers using the `clientInfo` name and version sent by the MCP client (`fast-agent-mcp <version>`, custom `implementation`, etc.).
- **Rotating Room Activity (`Last 10`):** keeps the Room Activity inspector compact by rotating the latest 10 emitted events and latest 10 delivery/poll frames (coalescing consecutive idle empty polls from the same client/cursor).
- **Client-side monitoring in `fast-agent`:** run `/mcp` in `fast-agent` to inspect live `POST (SSE)` and `POST (JSON)` channel activity timelines, open push stream status, and delivered/queued event counts alongside `/events`.

## Event Types

| Event | Delivery | Arguments | Description |
| --- | --- | --- | --- |
| `job.status_changed` | `poll`, `push` | `{"job_id": "..."}` | Fires when a job moves between `queued`, `running`, `done`, `failed`. |
| `system.pulse` | `poll`, `push` | `{}` | Server pulse event with no required arguments. |
| `webhook.only_alert` | `webhook` | `{}` | Non-pollable event for testing client UI handling. |

## Tools

- `start_job(job_id, description)` emits `job.status_changed` (`queued`).
- `advance_job(job_id, stage, detail)` emits `job.status_changed` for any stage.
- `get_job_details(job_id)` returns recorded stages for a job.

## Run Locally

From the `fast-agent` repo:

```bash
uv run examples/mcp/events/playground/app.py --port 8765
```

Open `http://127.0.0.1:8765` to get an isolated room URL, then copy the generated `fast-agent go --url ...` or `/mcp connect ...` command.

## Deploy to a Hugging Face Space

Create a **Docker** Space on Hugging Face and upload the contents of this directory (`app.py`, `Dockerfile`, `requirements.txt`, `README.md`, and `static/`):

```bash
hf repo create mcp-events-playground --repo-type space --space-sdk docker
hf upload <your-username>/mcp-events-playground examples/mcp/events/playground . --repo-type space
```
