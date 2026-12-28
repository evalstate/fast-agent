# Programmatic tool calling (PTC) demo

`--ptc` replaces an agent's tools with a single `exec_sandbox` tool. The model writes Python
that runs in a [pydantic-monty](https://github.com/pydantic/monty) sandbox. Each tool is an
async function in that sandbox, and only printed output and the final expression value come
back into context. When PTC is enabled, agent instructions encourage batching independent
read-only calls with `asyncio.gather`, inspecting every result, and keeping dependent steps,
approvals, and potentially conflicting mutations sequential.

For a tool-free comparison of the original and compact sandbox instructions, see the
[scenario panel, deterministic grader and offline review](contract_panel/README.md).

```bash
uv pip install fast-agent-mcp   # PTC is included in the core install (0.10.53+)
cd examples/ptc

# Direct tool calling: every order list passes through the model's context
uv run fast-agent go --no-ptc --servers orders \
  -m "Which EMEA customer has the highest total revenue from delivered orders? Include the runner-up."

# Programmatic tool calling: one script that fans out concurrent calls and aggregates in code
uv run fast-agent go --ptc --servers orders \
  -m "Which EMEA customer has the highest total revenue from delivered orders? Include the runner-up."
```

PTC is included as a standard feature from 0.10.53. See the
[generated PTC model defaults](https://fast-agent.ai/ref/config_file/#ptc-model-defaults)
for the catalog's current defaults.
Use `--ptc` / `--no-ptc` or a model string such as
`--model 'glm53flash?ptc=off'` (`on`, `true`, `off`, `false` are accepted).
Precedence is CLI flag, model query, `ptc.enabled` config, then model default.
Omit `ptc.enabled` or set it to `null` to follow the model default.
The bundled engine is `python-monty`; there is no user-facing engine selection.

PTC currently supports local POSIX environments only. When PTC is on only because of the
model default, Docker, remote, ACP-owned terminal/filesystem, custom environments and non-POSIX
hosts fall back to direct tools. An explicit `--ptc`, `ptc=on` or `ptc.enabled: true` is rejected
there until adapters are available.
For example, `--ptc --shell` exposes the local shell as `await shell(...)`. Configure limits
and directly exposed tools under `ptc:` in `fast-agent.yaml`.

PTC vocabulary **v1** is model-independent: `shell(command=..., working_directory=...,
background=..., timeout=..., check=...)`, unified `process`, and the file trio
`read_text_file` / `write_text_file` / `edit_file` (no `apply_patch`).
Enabled `subagent`, `attach_media`, and `get_resource` keep their names.
Direct-mode model profiles and return values are unchanged.

Use `ptc.direct_tools: ["shell"]` for the canonical direct shell in hybrid mode.
The temporary `ptc.function_names: profile` switch restores the previous per-model
PTC vocabulary for a matched comparison; the default is `canonical`. For example,
`uv run evals.py --function-names profile --list` prints the profile-arm commands
without calling a provider. Evals print and check the actual vocabulary and
rendered function names from the JSON results header, as well as every code result.
The card is vocabulary-neutral. The example leaves `function_names` commented so
the eval arm's environment setting is not overridden by YAML.
Benchmark routes can instead carry the temporary model query
`?ptc=on&ptc_names=profile` (or `canonical`), overriding YAML without a new
environment variable. This is a whole-contract comparison, not a names-only test.
`/tools` and result metadata identify vocabulary `1` (canonical) or `0` (profile).
See the [vocabulary and migration reference](../../docs/docs/ref/config_file.md#programmatic-tool-calling-ptc)
for collisions, legacy-name hints, signatures and settings.

When local shell or filesystem access is enabled, Python file functions pass through to the host
filesystem in the agent's working directory. They do not invoke tools or tool permission prompts;
this is not a filesystem sandbox. Reads are bounded to 512 KB binary or 4 MB text; even `read(n)`
loads the whole file. This pass-through may change or be removed as the design evolves.

The expected answer is Stark (C006) with $9,703.40, and the runner-up is Aperture (C012) with $6,385.75.

## Inspecting nested calls

ATIF exports keep the parent program and include a `ptc_calls` ledger in the
`exec_sandbox` observation's `extra` (`ptc_calls_schema: fast-agent.ptc-calls/v1`).
It records dispatched tool names, Python function names, IDs, resolved argument snapshots, and outcomes
in invocation order, without adding them to model-visible text or dumping filtered
nested results. Arguments may contain sensitive file contents or secrets.
Direct Python filesystem pass-through is **not** intercepted or recorded in this
ledger; it is not a complete execution audit. See the
[export metadata reference](../../docs/docs/ref/export_command.md#ptc-tool-call-metadata-in-atif)
for the schema, legacy/capture limitations, and privacy filtering.

## Evals

`evals.py` runs a handful of quick end-to-end checks through the real CLI. Each one checks the
answer and *how* the model got there (from the saved history). The checker imports
`PTC_TOOL_NAME` from the public `fast_agent.ptc` API to identify sandbox calls (`exec_sandbox`
in the current runtime), rather than relying on the legacy `execute_python` name:

| Case | Checks |
| --- | --- |
| `orders` | unprompted batching: awaited `gather` plus ≥2 `orders__get_orders` dispatches in one `exec_sandbox` invocation |
| `tool-image` | an MCP tool image reaches the model when the script returns its handle |
| `tool-image-select` | several images fetched; exactly one returned and shown |
| `resource-image` | `get_resource` on an image resource (`swatch://west`) |
| `attach-media` | `attach_media` from a script stages `assets/swatch-attach.png` |
| `subagents` | explicitly requested batching: awaited `gather` plus ≥2 `subagent` dispatches in one `exec_sandbox` invocation |
| `slash-direct` | `slash_command` stays a direct tool rather than a sandbox function |

The orders prompt asks only for the revenue ranking, not parallelism. The batching checks parse
Python (`code` or freeform `input`) for `await asyncio.gather(...)` or `await gather(...)` and
match nested dispatch metadata by parent call ID. Comments and strings do not count, nor do
calls spread across separate scripts. This is evidence that the model requests batching, **not
proof of runtime overlap**: the checker does not trace data flow into `gather` or measure timing.

The swatch colours exist only in the image pixels, so the media cases pass only if the image
actually reached the model.

```bash
uv run evals.py                 # all cases, default model from fast-agent.yaml
uv run evals.py --model sonnet  # another model
uv run evals.py tool-image      # one case
uv run evals.py --list          # print each case's command to run and watch it by hand
```

The cases use `agent-cards/ptc-eval.md`, which enables the `orders` and `media`
(`media_server.py`) servers, shell, subagents and harness tools.
