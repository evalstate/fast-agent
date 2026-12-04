<p align="center">
  <a href="https://fast-agent.ai">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/docs/assets/brand/fast-agent-lockup-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="docs/docs/assets/brand/fast-agent-lockup-light.svg" />
      <img alt="fast-agent" src="docs/docs/assets/brand/fast-agent-lockup-dark.svg" width="420" />
    </picture>
  </a>
</p>

<p align="center">
  <strong>Fast, high-signal coding agent, MCP workstation, and multi-agent harness for the terminal.</strong>
</p>

<p align="center">
  <a href="https://fast-agent.ai"><img src="https://img.shields.io/badge/docs-fast--agent.ai-f59e0b" alt="Docs" /></a>
  <a href="https://pypi.org/project/fast-agent-mcp/"><img src="https://img.shields.io/pypi/v/fast-agent-mcp?color=%2334D058&label=pypi" alt="PyPI" /></a>
  <a href="https://github.com/evalstate/fast-agent/actions/workflows/main-checks.yml"><img src="https://github.com/evalstate/fast-agent/actions/workflows/main-checks.yml/badge.svg" alt="CI" /></a>
  <a href="https://discord.gg/xg5cJ7ndN6"><img src="https://img.shields.io/discord/1358470293990936787" alt="Discord" /></a>
  <a href="https://pepy.tech/projects/fast-agent-mcp"><img src="https://img.shields.io/pepy/dt/fast-agent-mcp?label=downloads" alt="Downloads" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/pypi/l/fast-agent-mcp" alt="License" /></a>
</p>

---

## Quick Start

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install or upgrade the CLI
uv tool install -U fast-agent-mcp

# Verify providers, OAuth, and terminal capabilities
fast-agent check

# Start an interactive coding session with shell + programmatic tool calling
fast-agent go -x
```

Common launch flags:

```bash
# Pick a model and enable shell + built-in subagents
fast-agent go --model opus -xx

# Connect directly to a remote MCP server (Streamable HTTP with OAuth)
fast-agent go --url https://huggingface.co/mcp

# Enable built-in image generation and inline terminal rendering
fast-agent go --image-gen

# Auto-configure local models via llama.cpp
fast-agent model llamacpp
```

Inside a session, run shell commands with `!`, attach MCP servers with `/mcp connect`, manage skills with `/skills`, and install plugins with `/plugins add`. See the **[Installation & Quick Start Guide](https://fast-agent.ai/getting_started/installation/)**.

---

## Programmatic Tool Calling & Tool Search (`pydantic-monty`)

Instead of serializing dozens of tool round-trips through the context window, **`fast-agent`** lets models write concise async Python executed inside a fast [`pydantic-monty`](https://github.com/pydantic/monty) sandbox:

- **Concurrent orchestration**: batch independent shell commands, file reads, and MCP calls with `asyncio.gather(...)`, then filter and aggregate before returning a compact summary.
- **On-demand Tool Search (`search_tools`)**: large MCP tool catalogs stay deferred behind deterministic BM25F lexical search (`--ptc`), keeping prompts lean while preserving full static type-checking inside the sandbox. Use `--ptc-all` to expose all stubs upfront.
- **Persistent cell state**: keep structured intermediate values across sandbox turns via `store()` / `load()`.

See **[CLI Reference (`fast-agent go`)](https://fast-agent.ai/ref/go_command/)** and **[Configuration](https://fast-agent.ai/ref/config_file/)**.

---

## Pareto-Optimal Performance with Published Traces

Every harness decision in `fast-agent` is validated on **Terminal-Bench** and **DeepSWE** across both open-weights and proprietary models — with **published ATIF traces, per-trial cost breakdowns, and `atif-scan` audits** for every run.

<p align="center">
  <a href="https://fast-agent.ai/benchmarks/">
    <img src="docs/docs/assets/benchmarks/tb4-subset/cost.webp" alt="fast-agent Pareto frontier: accuracy vs cost on Terminal-Bench" width="820" />
  </a>
</p>

Explore interactive leaderboards, model comparisons, and raw trial traces at **[fast-agent.ai/benchmarks](https://fast-agent.ai/benchmarks/)**.

---

## Herdr (`hc`) Integration

Run `fast-agent -x` inside [Herdr](https://herdr.dev) / [`herdr-core`](https://github.com/herdrdev/herdr-core) (`hc`) for persistent terminals and live multi-agent orchestration:

- **Automatic detection**: reports live `working` / `idle` / `blocked` status over OSC 7501 and tracks child workers across git worktrees and remote machines.
- **Human-in-the-loop takeover**: every worker runs in a real terminal you can inspect, steer, or take over at any time.
- **Prompt-cache keep-warm**: automatically keeps your provider prompt cache warm while waiting on long-running workers without mutating conversation history.

<p align="center">
  <img src="docs/docs/guides/herdr-coordination.png" alt="fast-agent coordinating child workers inside Herdr with PTC sandbox and live cache warming" width="880" />
</p>

Read the **[Herdr Guide](https://fast-agent.ai/guides/herdr/)** and **[Prompt-Cache Keep-Warm Guide](https://fast-agent.ai/guides/cache_warming/)**.

---

## Best-in-Class MCP Support

`fast-agent` is a full-featured Model Context Protocol client and server runtime covering Streamable HTTP, STDIO, OAuth, Elicitations, Sampling with Tools, **Skills over MCP** (`io.modelcontextprotocol/skills` with SHA-256 manifest verification), and **MCP Events** (SEP-3415 poll and push streams).

Run `/mcp status` to inspect negotiated protocol era (`modern` / `legacy`), live `POST (JSON)` & `POST (SSE)` activity timelines, capability badges, and extension availability:

<p align="center">
  <img src="docs/docs/assets/readme/mcp-transport.png" alt="fast-agent /mcp status transport diagnostics showing Streamable HTTP JSON/SSE timelines, Skills over MCP, and MCP Events" width="880" />
</p>

### Live MCP Demonstration Servers

Try these hosted servers right from an interactive session:

| Server | Demonstrates | Connect Command |
| --- | --- | --- |
| **[MCP Events Test Lab](https://mcp-events.fast-agent.ai)** | SEP-3415 poll/push event streams, replay, revocations ([source](examples/mcp/events/playground)) | `/mcp connect https://mcp-events.fast-agent.ai/mcp --name events` |
| **[MCP Tasks Playground](https://mcp-tasks.fast-agent.ai)** | SEP-2663 async jobs, `input_required`, cancellation, TTL | `/mcp connect https://mcp-tasks.fast-agent.ai/mcp --name tasks` |
| **[WebCam MCP](https://webcam.fast-agent.ai)** | Webcam capture, screenshots, and live MCP Events | `/mcp connect "https://webcam.fast-agent.ai/mcp?user=<id>"` |
| **[Hugging Face MCP](https://huggingface.co/mcp)** | Streamable HTTP, OAuth, SSE progress, Skills over MCP | `/mcp connect https://huggingface.co/mcp --name hf` |

See **[MCP Transport Diagnostics](https://fast-agent.ai/mcp/mcp-inspect-transport/)**, **[Skills over MCP](https://fast-agent.ai/mcp/skills-over-mcp/)**, and **[MCP Events](https://fast-agent.ai/mcp/events/)**.

---

## Inline Image Generation & Terminal Graphics

Pass `--image-gen` (or `--image-gen=<model>`) to enable built-in `generate_image` and `edit_image` tools across OpenAI/Codex, xAI, and Google. Generated and attached images render inline via Kitty, Sixel, or halfcell graphics and scroll naturally with terminal history:

<p align="center">
  <img src="docs/docs/assets/readme/image-gen-terminal.png" alt="fast-agent go --image-gen generating and rendering an image inline in the terminal" width="840" />
</p>

Verify your terminal's graphics protocol anytime with `fast-agent check terminal --image`.

---

## Plugins & `/stats` Usage Analytics

Extend `fast-agent` with reusable slash commands and post-turn displays via `fast-agent plugins add <name>` — including `usage-tracker` (`/stats`, `/cost`, `/performance`), `edit-assistant` (`/peek`, `/edit-last`), and `session-finder`:

<p align="center">
  <img src="docs/docs/assets/readme/stats-dashboard.png" alt="fast-agent /stats 30d output from the usage-tracker plugin showing tokens, cost, cache hit rate, model mix, and activity rhythm" width="760" />
</p>

```bash
fast-agent plugins add usage-tracker
```

See the **[Plugins Guide](https://fast-agent.ai/agents/plugins/)**.

---

## Documentation

Full guides, configuration references, and API docs live at **[fast-agent.ai](https://fast-agent.ai)**:

| Topic | Link |
| --- | --- |
| Getting Started & Installation | [fast-agent.ai/getting_started](https://fast-agent.ai/getting_started/installation/) |
| Models, Providers & Local Overlays (`llama.cpp`, HF, Codex, Anthropic, OpenAI, Gemini, xAI) | [fast-agent.ai/models](https://fast-agent.ai/models/llm_providers/) |
| Agents, Workflows & AgentCards | [fast-agent.ai/agents](https://fast-agent.ai/agents/) |
| MCP Client, Server, OAuth, Events & Skills | [fast-agent.ai/mcp](https://fast-agent.ai/mcp/) |
| Editor Integration (ACP — Zed, JetBrains, Neovim) | [fast-agent.ai/acp](https://fast-agent.ai/acp/) |
| Agent Skills & Context Compaction | [fast-agent.ai/guides/skills](https://fast-agent.ai/guides/skills/) · [Compaction](https://fast-agent.ai/guides/compaction/) |
| Benchmarks & Published Traces | [fast-agent.ai/benchmarks](https://fast-agent.ai/benchmarks/) |
| Community & Support | [Discord](https://discord.gg/xg5cJ7ndN6) · [Issues](https://github.com/evalstate/fast-agent/issues) |

## License

Apache 2.0 — see [LICENSE](LICENSE).
