<p align="center">
  <a href="https://fast-agent.ai">
    <img alt="fast-agent — The harness your model deserves." src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/readme/hero-banner.png" width="900" />
  </a>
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
# Install the CLI
uv tool install -U fast-agent-mcp

# Verify providers, OAuth, and terminal capabilities
fast-agent check

# Start an interactive coding session with shell access
fast-agent -x
```

To upgrade the CLI later, run `fast-agent update`.

Common launch flags:

```bash
# Pick a model and enable shell + built-in subagents
fast-agent --model opus -xx

# Connect directly to a remote MCP server (Streamable HTTP with OAuth)
fast-agent --url https://huggingface.co/mcp

# Enable built-in image generation and inline terminal rendering
fast-agent --image-gen

# Auto-configure local models via llama.cpp
fast-agent model llamacpp
```

[Watch a quick Git review in Live fullscreen](https://fast-agent.ai/guides/tui/#shell-integration) or try it yourself with `! git status`.

Attach MCP servers with `/mcp connect`, manage skills with `/skills`, and install plugins with `/plugins add`. See the **[Installation & Quick Start Guide](https://fast-agent.ai/getting_started/installation/)**.

---

## Programmatic Tool Calling & Tool Search (`pydantic-monty`)

With [programmatic tool calling (Code Mode)](https://fast-agent.ai/guides/ptc/), the model writes async Python that runs in [Monty](https://github.com/pydantic/monty), the default sandbox provider. It can run independent calls concurrently with `asyncio.gather(...)`, filter results before returning them to the conversation, and keep intermediate values across turns with `store()` and `load()`.

For large tool catalogs, `search_tools()` uses BM25F to find matching functions without sending every definition upfront. The sandbox still type-checks calls to deferred functions by default. Try it with Hugging Face on macOS or Linux:

```bash
fast-agent --ptc-search --url 'https://huggingface.co/mcp?bouquet=ptc'
```

Open `/tools` to see what the model receives. **API** lists tools sent with the request, including `exec_sandbox`. **Upfront** functions are described inside that sandbox tool. **Searchable** functions stay callable by name, and the model can look up their definitions with `search_tools()`.

To give the model a definition yourself, run `/tools select`. Press **Space** to check a function and **Enter** to add a `^tool:` mention to your draft. This doesn't run the function.

<p align="center">
  <picture>
    <source media="all" srcset="./docs/docs/assets/readme/ptc-tool-select.png" />
    <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/readme/ptc-tool-select.png" alt="Two functions checked in /tools select. Dataset rows is already in context at +0 tokens; dataset structure would add 702 tokens." width="880" />
  </picture>
  <br />
  <sub>Checkboxes select definitions for the next message. A filled dot means the model already has the definition, so only the second selection adds tokens.</sub>
</p>

See **[CLI Reference (`fast-agent go`)](https://fast-agent.ai/ref/go_command/)** and **[Configuration](https://fast-agent.ai/ref/config_file/)**.

---

## Pareto-Optimal Performance with Published Traces

Every harness decision in `fast-agent` is validated on **Terminal-Bench** and **DeepSWE** across open-weights and proprietary models — benchmarked directly against leading harnesses (`Codex`, `Claude Code`, `Grok Build`, `mini-SWE-agent`) with **published ATIF traces, per-trial costs, and `atif-scan` audits**. On the Terminal-Bench 4.1 subset, `fast-agent` with GPT-6.1 Sol reaches **62.1% at $95** — outscoring Codex on the same model and approaching top Claude Code runs at ~10× lower cost.

<p align="center">
  <a href="https://fast-agent.ai/benchmarks/">
    <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/readme/pareto-harnesses.png" alt="Terminal-Bench 4.1 Pareto frontier comparing fast-agent against Codex, Claude Code, and Grok Build" width="880" />
  </a>
</p>

Explore interactive leaderboards, model comparisons, and raw trial traces at **[fast-agent.ai/benchmarks](https://fast-agent.ai/benchmarks/)**.

---

## Built for Real Terminals

`fast-agent go` opens **Live fullscreen** on supported terminals. Press **?** at an empty prompt for shortcuts, or type `/` to browse commands. **F3** cycles the View Mode through **Clean → Compact → Standard → Detailed** (default: **Clean**). **Shift+F3** cycles backwards. **F4** opens the inspector for timing, token usage, costs and MCP activity.

Run [`fast-agent go --model`](https://fast-agent.ai/models/#selecting-a-model) to choose a model. Type to filter, press **Tab** for **My Models** or **Not ready**, and **Enter** to select. In a chat, use **Ctrl+x** then **m** to switch models or **Ctrl+x** then **i** to insert a name into your draft.

Press **Shift+↑** to focus the transcript. On an assistant reply, press **c** to copy the full message as Markdown. To inspect a call without leaving **Clean**, use **↑** or **↓** to select a tool group, then **Enter** to open it. Press **Esc** to return to your draft.

<p align="center">
  <picture>
    <source media="all" srcset="./docs/docs/assets/tui/whoami-expanded.png" />
    <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/tui/whoami-expanded.png" alt="Live transcript expanded to show Python searching for the Hugging Face profile tool, calling it and printing the result." width="740" />
  </picture>
  <br />
  <sub>One question, two steps: find the profile tool, then call it. <a href="https://fast-agent.ai/guides/tui/#inspect-an-mcp-call">Watch the walkthrough</a>.</sub>
</p>

For native history and mouse selection on POSIX terminals, press **Ctrl+O** in chat to switch between fullscreen and scrollback, or start with `fast-agent go --live-mode scrollback`. Windows uses fullscreen for chat. One-shot prompts use scrollback automatically on capable terminals.

Live supports **OSC 133** prompt marks, **OSC 7501** lifecycle status and **DEC Mode 2026** synchronized output. Run `fast-agent check terminal` to check graphics and status support. See the [terminal guide](https://fast-agent.ai/guides/tui/) or [Migrating to Live](https://fast-agent.ai/guides/migrating-to-0-11/).

---

## Herdr (`hc`) Integration

Run `fast-agent -x` inside [Herdr](https://herdr.dev) / [`herdr-core`](https://github.com/herdrdev/herdr-core) (`hc`) for persistent terminals and live multi-agent orchestration:

- **Automatic detection**: reports live `working` / `idle` / `blocked` status over OSC 7501 and tracks child workers across git worktrees and remote machines.
- **Human-in-the-loop takeover**: every worker runs in a real terminal you can inspect, steer, or take over at any time.
- **Prompt-cache keep-warm**: automatically keeps your provider prompt cache warm while waiting on long-running workers without mutating conversation history.

<p align="center">
  <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/guides/herdr-coordination.png" alt="fast-agent Live shows two running Herdr checks in the Tasks &amp; Queue inspector" width="880" />
</p>

Read the **[Herdr Guide](https://fast-agent.ai/guides/herdr/)** and **[Prompt-Cache Keep-Warm Guide](https://fast-agent.ai/guides/cache_warming/)**.

---

## Best-in-Class MCP Support

`fast-agent` is a full-featured Model Context Protocol client and server runtime covering Streamable HTTP, STDIO, OAuth, Elicitations, Sampling with Tools, **Skills over MCP** (`io.modelcontextprotocol/skills` with SHA-256 manifest verification), and **MCP Events** (SEP-3415 poll and push streams).

Open `/mcp`, select a server and press **Tab** to reach **Tools**. With PTC enabled, **Ctrl+F** cycles through **All → In context → Not shown → Called** here and in `/tools`. Press **t** to open the selected tool in `/tools`. Call counts (×N) come from the agent's retained history.

<p align="center">
  <picture>
    <source media="all" srcset="./docs/docs/assets/tui/mcp-called.png" />
    <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/tui/mcp-called.png" alt="The Hugging Face Tools tab filtered to Called. Both functions ran once, but only daily papers has a filled dot." width="880" />
  </picture>
  <br />
  <sub>Both functions ran once (×1). Only daily papers has its definition in context (●).</sub>
</p>

The **Connection** tab shows the negotiated protocol era (`modern` or `legacy`), capabilities and extensions. The **Activity** tab shows live `POST (JSON)` and `POST (SSE)` timelines:

<p align="center">
  <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/readme/mcp-transport.png" alt="Live MCP Activity tab showing a modern Streamable HTTP connection, POST JSON and SSE timelines, and per-method counts" width="880" />
  <br />
  <sub>Transport activity from a local MCP demo server.</sub>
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

## Inline Image Generation

Pass `--image-gen` (or `--image-gen=<model>`) for built-in `generate_image` and `edit_image` tools across OpenAI/Codex, xAI, and Google. Generated images render inline via Kitty, Sixel, or halfcell graphics and scroll naturally with your terminal history — verify graphics support with `fast-agent check terminal --image`:

<p align="center">
  <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/readme/image-gen-terminal.png" alt="Live transcript showing the generate_image tool and a retro space-cat poster rendered inline via Sixel" width="840" />
  <br />
  <sub>Inline Sixel rendering with a sample image returned by a local test endpoint.</sub>
</p>

---

## Plugins, Usage Analytics & Session Management

Extend `fast-agent` with lightweight Python plugins installed globally or per-project (`fast-agent plugins add <name>` or `/plugins add` inside a session):

- **Composable extensions**: add custom slash commands, tab-completers, tools, and post-turn hooks/displays without forking the harness.
- **Cross-workspace session management (`session-finder`)**: index and search past sessions across repositories and worktrees by text, directory, or time window, read structured transcript excerpts, and jump straight back into live or archived sessions in Herdr or via resume commands.
- **Usage & cost analytics (`usage-tracker`)**: `/stats`, `/cost`, and `/performance` with per-turn cost/TTFT bars and a multi-machine SQLite ledger, plus `edit-assistant` (`/peek`, `/edit-last`).

<p align="center">
  <img src="https://raw.githubusercontent.com/evalstate/fast-agent/main/docs/docs/assets/readme/stats-dashboard.png" alt="Live /stats 7d dashboard showing token and cost totals, cache hit rate, model mix, and an hourly activity heatmap" width="760" />
  <br />
  <sub>The usage-tracker dashboard with sample usage data.</sub>
</p>

```bash
fast-agent plugins add usage-tracker
fast-agent plugins add session-finder
```

See the **[Plugins Guide](https://fast-agent.ai/agents/plugins/)**.

---

## Documentation

Full guides, configuration references, and API docs live at **[fast-agent.ai](https://fast-agent.ai)**:

| Topic | Link |
| --- | --- |
| Getting Started & Installation | [fast-agent.ai/getting_started](https://fast-agent.ai/getting_started/installation/) |
| Live Terminal & Tool Inspection | [Terminal guide](https://fast-agent.ai/guides/tui/) · [Terminal reference](https://fast-agent.ai/ref/terminal/) |
| Code Mode & Trace Export | [PTC (Code Mode)](https://fast-agent.ai/guides/ptc/) · [Agent Traces](https://fast-agent.ai/guides/agent-traces/) · [ATIF](https://fast-agent.ai/guides/atif/) |
| Models, Providers & Local Overlays (`llama.cpp`, HF, Codex, Anthropic, OpenAI, Gemini, xAI) | [fast-agent.ai/models](https://fast-agent.ai/models/llm_providers/) |
| Agents, Workflows & AgentCards | [fast-agent.ai/agents](https://fast-agent.ai/agents/) |
| MCP Client, Server, OAuth, Events & Skills | [fast-agent.ai/mcp](https://fast-agent.ai/mcp/) |
| Editor Integration (ACP — Zed, JetBrains, Neovim) | [fast-agent.ai/acp](https://fast-agent.ai/acp/) |
| Agent Skills & Context Compaction | [fast-agent.ai/guides/skills](https://fast-agent.ai/guides/skills/) · [Compaction](https://fast-agent.ai/guides/compaction/) |
| Benchmarks & Published Traces | [fast-agent.ai/benchmarks](https://fast-agent.ai/benchmarks/) |
| Community & Support | [Discord](https://discord.gg/xg5cJ7ndN6) · [Issues](https://github.com/evalstate/fast-agent/issues) |

## License

Apache 2.0 — see [LICENSE](LICENSE).
