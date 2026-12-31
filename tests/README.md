# Running and profiling tests

Run the suites locally:

```sh
uv run pytest tests/unit -n auto -q --durations=20
uv run pytest tests/integration -n 2 --dist loadfile -q --durations=20
```

CI splits the unit suite into three jobs per Python version. To reproduce
the UI, commands and PTC job, use work stealing:

```sh
uv run pytest tests/unit/fast_agent/ui tests/unit/fast_agent/commands \
  tests/unit/fast_agent/ptc -n auto --dist=worksteal -q
```

In `test_ptc_direct_calls.py`, workers start a loopback FastMCP recorder on
first use. Share only the server process: each test needs fresh clients and
its own receipt directory so a late call cannot affect another test. Keep
the separate stdio smoke test for the subprocess transport.

Integration tests use real local servers. `loadfile` keeps each module on one
worker so module-scoped ACP process fixtures are reused. MCP test ports are
allocated dynamically, including when separate suite runs overlap. Docker
tests skip when Docker is unavailable. Select the integration directory without
`-m integration`: some legitimate harness and adapter tests have no marker.

To profile elapsed test work, omit `-n` and `--dist`. Compare `setup`, `call`,
and `teardown` durations as well as total wall time; worker startup and repeated
fixture setup can outweigh parallelism for small selections. Use the same
machine and worker count for before/after comparisons.

The main avoidable costs found in the October 2026 audit were repeated SDK
imports in child processes, production startup grace periods in unrelated
process tests, and oversized image fixtures. Keep fresh subprocesses for import
isolation contracts, but batch cases with identical ambient configuration. Tests
of process polling should synchronize on output; startup grace itself is covered
in `unit/fast_agent/tools/test_background_launch_settle.py`.

Prefer observable behavior and independent inputs over reconstructing expected
results from production tables. The catalog filtering test uses a small input
with duplicates, a retired model, and a second provider, so it can detect broken
filtering and ordering without copying the live catalog.

## PTC catalog coverage

The canonical vocabulary test checks every model with `auto` and every
explicit shell profile on a model whose native shell differs from canonical
PTC. To run the full model × profile matrix instead:

```sh
FAST_AGENT_TEST_PTC_EXHAUSTIVE=1 uv run --locked pytest -q \
  tests/unit/fast_agent/ptc/test_ptc_vocabulary.py::test_catalog_ptc_contract
```

## Optional dependencies

CI also runs the tests below on Python 3.14 and fails on any skip. The
`optional-tests` group supplies the DuckDB **CLI**, separate from the Python
package installed by `batch-parquet`. Disable Python UTF-8 mode so the pipe
encoding tests can exercise a non-UTF-8 locale.

```sh
PYTHONUTF8=0 uv run --locked --python 3.14 --group optional-tests \
  --extra privacy --extra batch-parquet --extra trackio pytest -v -ra \
  tests/unit/fast_agent/privacy/test_viterbi.py \
  tests/unit/fast_agent/batch/test_input.py::test_parquet_rows_and_count_with_duckdb_engine \
  tests/unit/fast_agent/batch/test_duckdb_cli_encoding.py \
  tests/unit/fast_agent/batch/test_trackio_install.py
```

## MCP catalog request budgets

```sh
uv run pytest -q tests/integration/mcp_2026/test_catalog_request_budget.py \
  tests/integration/mcp_2026/test_modern_subscriptions.py \
  tests/integration/api/test_tool_list_change.py
```

The catalog tests drive the real agent and SDK against an in-process HTTP peer.
Assert on the JSON-RPC methods the peer receives, not calls to a Python listing
helper: an SDK hit may not send a request. Count startup separately from turns.
For persistence, create a fresh agent and SDK client sharing only the temporary
cache directory. Check the tag on the first invocation as well as the absence
of a list request. The peer uses the PR 81 prototype: per-tool
`_meta["io.modelcontextprotocol/primitiveTag"]` in place of `Tool.tag`, a
matching request pin and HTTP header, boolean `stale` on accepted calls and
HTTP 409 / JSON-RPC `-32030` on rejection. No collection tags are needed.

Use the real Streamable HTTP server for subscription and listener rotation
budgets, and the stdio test for legacy notification handling. Observe local
state while waiting for changes; polling with MCP calls can mask a missed
notification or inflate the counts.

### PTC definition transitions

```sh
uv run pytest -q tests/unit/fast_agent/ptc/test_ptc_{late_functions,tool_sources}.py \
  tests/integration/mcp_2026/test_catalog_request_budget.py
```

`test_definition_transitions` replays one sequence of updates, reversions,
removals and restoration from different starting exposures. Check the actual
model input as well as the pre-step badge. The HTTP cases add visible search,
tag rotation, unseen siblings, call preparation and request counts.

For a local interop demo with the sibling HF server, run in separate terminals:

```sh
# From fast-agent. Use a local test instance only; the salt endpoint is for tests.
DEFINITION_TAGS_TEST=true MCP_WORKERS=0 WEB_APP_PORT=38123 pnpm -C ../hf-mcp-server/packages/app dev
uv run fast-agent go --ptc-search --url 'http://127.0.0.1:38123/mcp?anon&bouquet=search&gradio=none'
```

Use `^tool:` to send one function definition, leaving its siblings unseen.
Rotate all tags with `curl -X POST 'http://127.0.0.1:38123/api/definition-tags/salt?value=v2'`
(add the metrics password header if configured). Run `/tools cache refresh`,
then `/tools`: only the exposed function should show `changed`. Send another
message to deliver its update once. The prototype emits and echoes tags; HF
does not reject calls based on the per-tool tag.
