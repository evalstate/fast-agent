# PTC by default and configured MCP discovery

2027-01-01 · proposal, not a change to runtime policy

Make PTC the **implicit** default on supported hosts. Keep harness permissions
opt-in. Give the model one way to find configured servers by purpose, without
making it read configuration files, ask a public registry, or learn the UI.

## What actually drifts

The runtime is current. `a779ff305` unified the inventory and management paths.
[Completion](../../src/fast_agent/ui/prompt/completer.py) and
[the harness](../../src/fast_agent/commands/harness.py) both reach the
agent's [server inventory](../../src/fast_agent/mcp/server_lifecycle.py).
The model and the user don't get the same evidence for choosing a server:

| Request | Current result for a detached `kb` with description `Project API documentation` |
| --- | --- |
| User: `/connect ` | Offers the registry key with description and target/source hints. |
| Model: `slash_command("/mcp")` | Status of attached servers. No hint about `kb` in the empty case. |
| Model: `slash_command("/mcp list")` | `Configured but detached: kb` — no description. |
| Model: `slash_command("/connect kb")` | Not allow-listed. |
| Model: `slash_command("/mcp connect kb")` | Ad-hoc stdio request, rejected without shell access. **Not** a configured lookup. |
| Model: `slash_command("/mcp attach kb")` | The intended configured path; accepts a selector from the list. |

`search_tools` indexes functions, not detached definitions. The optional
[discovery tools](../../src/fast_agent/discovery/tools.py) search registries and
URLs and attach cards/endpoints, not local configured keys. Don't widen either
authority by enabling PTC. `harness_tools` is off in standard mode; a change
only to that feature won't help a standard agent.

Help is another drift point. Connect flags, discovery metadata, model-facing
edits and `/mcp help` overlap across `mcp/connect_targets.py`,
`commands/command_discovery.py` and `commands/harness.py`. For example, the
model-facing `/commands tools` still says “select PTC functions” while the
draft-editing action is intentionally hidden. Generate discoverable actions
and examples from the allowed operations, not a copy of terminal help.

## What the model pays for

Local probe: `McpAgent`, `generic.test`, shell enabled, no skills or attached
servers, canonical names, JSON code tool. Compact UTF-8 JSON of the listed
tools' name, description and input schema. These are **bytes**, not token or
billing estimates; they exclude system instructions, source notices and results.

| Tool surface | Direct | PTC |
| --- | ---: | ---: |
| Shell only | 4,379 | 7,700 |
| Plus existing harness | 5,082 | 8,279 |
| Plus prototype `mcp_servers(query="", limit=10)` | 5,384 | 8,539 |
| Plus prototype `mcp_attach(key)` as well | 5,615 | 8,726 |

The current harness doesn't preload the manual. On demand, `/commands` was
751 bytes, `/commands mcp` 2,921, `/commands mcp attach` 311 and `/commands
--json` 9,756. The list can be very cheap if the model already knows the
command. The issue is opaque names and extra rounds, not just text volume.

[PTC deferral](../../src/fast_agent/ptc/runtime.py) excludes built-ins and
directly exposed functions, including harness built-ins even with `--ptc-search`.
Canonical auto search activates above 32,768 bytes of eligible stubs. Making the
two prototype functions eligible and forcing search just for them raised the
8,726-byte surface to 9,142. With an unrelated function already activating
search, both prototypes added **zero** schema bytes when deferred, versus 447
upfront. Discovery still costs a call and result. Don't force search to save
two short signatures. Separate built-in ownership (routing, reserved names)
from eligibility for deferral; keep `--ptc-all` and direct mode functional.

## Suggested first changes

1. **Default, not force.** In [model parameters](../../src/fast_agent/llm/model_database.py)
   and [resolution](../../src/fast_agent/llm/resolved_model.py), invert the implicit
   fallback for real models, including uncatalogued routes. Keep synthetic
   fast-agent models direct, preserve the explicit Sol and Astra Chat exceptions,
   and document exceptions instead of generating an allow-list. Don't change
   `ptc.enabled: null` to `true`: explicit requests fail on unsupported hosts;
   defaults fall back. Preserve saved session mode and CLI → model query →
   config → default precedence for new sessions. Treat a missing model before
   binding separately from a resolved unknown route.
2. **Read-only discovery first.** Under harness permission, offer `mcp_servers`
   over the live inventory. Filter by key, label and description, bound results,
   include phase and a valid next action. Return only allow-listed metadata;
   never serialize settings, command arguments, URLs, headers, environment
   values or failure details. Share candidate selection and description lookup
   with completion, not its rendered hints. No probes, launches or OAuth.
   For the first version return the properly quoted `/mcp attach <label>` or
   `/mcp reconnect <label>` for `slash_command`; don't ask the model to guess.
3. **Measure before adding mutations.** If selector or quoting errors persist,
   add `mcp_attach(key)` for configured entries only. Revalidate against
   `inventory.attachable` and use the exact selected key, never a fallback to
   ad-hoc execution. Share the noninteractive runtime and instruction refresh.
   New tools are usable in the next sandbox call. Keep `slash_command` direct
   for less common management operations. Don't create a tool per server.

Test with opaque names, duplicate labels, global/project overrides, hidden
runtime entries, failed vs detached servers, provider-managed entries and
disabled harnesses. Compare the same fixture through completion and the model;
assert no secrets or side effects and verify the next call reaches the right
server. Compare rounds, wrong attachments, successful first tool use and
context bytes with and without search already active.

## Evidence and limits

34 of 172 base catalog IDs defaulted on; 137 inherited off and one explicitly
opted out. Provider overrides are separate. An in-memory simulation changing
implicit catalog and unknown-route defaults while retaining the exceptions
above passed 1,392 of 1,405 focused tests (baseline 1,405). The 13 failures
were in default expectations for older models, generic, DeepSeek Pro, Ergo and
Glimmer including discovered deployments. This is not a full-suite result or
evidence of model quality. The selection covered PTC policy/search, harness,
global completion, MCP handlers, model factory/database/URL discovery and the
Ergo and router profile tests.

Same-version on/off pairs in [Terminal-Bench 2.1](../benchmark_data/runs/)
are mixed: NemoChonk Nano 0.11.6 High 84.27 → 85.39 and XHigh 83.60 → 85.39;
Qwen4 35B High 0.10.80 81.12 → 78.20 (historical pair, not the later 0.11.9
PTC rerun). Neither comparison measures server selection. Treat default-on as
a consistency decision, keep `--no-ptc`, and evaluate small and unknown
models on representative work before release.
