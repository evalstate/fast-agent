---
title: PTC (Code Mode)
description: Let the model call tools from Python, combine results and return just what it needs.
social:
  title: PTC (Code Mode)
  tagline: Call tools from Python and keep large results out of context.
  alt: fast-agent social card — PTC (Code Mode)
---

# PTC (Code Mode)

**Programmatic tool calling (PTC)** lets the model write a short Python
program to use tools. You still ask a question in plain language.

Imagine asking which two customers had the highest sales last month. With
direct tool calls, the model might read a list of customers and then a page
of orders for each one. In Code Mode, a single program can fetch the orders
in parallel, add up the totals and return just two names and amounts.

## Where the code runs

The model sends Python to a tool called `exec_sandbox`. **[Monty](https://github.com/pydantic/monty)**
(`pydantic-monty`) is the default sandbox provider, bundled with fast-agent.
You don't need a separate Python installation for the sandbox.

Inside the sandbox, tools look like Python functions. The model gets the
program's printed output and final expression, rather than every intermediate
tool result. It can also use `store()` and `load()` to reuse a result in
a later step.

The sandbox restricts Python, but the tools it calls can still have real
effects. For example, enabling `--shell` gives the agent access to your
local shell. You don't need shell access for the example below.

## Try it with Hugging Face

On a local macOS or Linux terminal, start fast-agent with tool search enabled:

```bash
fast-agent go --ptc-search --url 'https://huggingface.co/mcp?bouquet=ptc'
```

Choose a model and sign in if prompted. Then ask:

```text
Find three trending papers on Hugging Face. Return only their titles and links.
```

The model can use `search_tools()` to find the relevant Python function
and then call it to get the papers. In Live fullscreen, press **Shift+↑**
to enter the transcript, **↑** to move from the reply to its tool group,
and **Enter** to open it. Expand a step to see the Python
and its result. [Watch a tool search and call](tui.md#inspect-an-mcp-call).

## What does the model know about a tool?

A *stub* describes how to call a function: its name, parameters and return
type. Open `/tools` to see which definitions the model gets:

- **API** lists tools sent with each request, including `exec_sandbox`.
- **Upfront** functions have stubs in the sandbox description.
- **Searchable** functions are callable by name even before the model sees
  their stubs. The model can look them up as needed.

Already know which function to use? Run `/tools select`, press **Space**
to check it and **Enter** to add a `^tool:` mention to your draft. Sending
the message gives the model the definition without running the function.

![Two checked functions in the tool picker. Only dataset rows has a filled dot.](../assets/readme/ptc-tool-select.png)

Here both functions are selected, but the model already has the first
definition (`●`). Only the second (`○`) adds tokens. Press **Ctrl+F** to
filter by visibility or see which tools actually ran. The same filter works
in the [Tools tab for one MCP server](../mcp/client-servers.md#inspect-tools-by-server).

## What a batch looks like

For example, if a server provides `get_orders(customer_id=...)` returning
a list, the model can count orders for two customers without printing the
orders themselves:

```python
ids = ["alice", "bob"]
orders = await asyncio.gather(*[get_orders(customer_id=i) for i in ids])
print({i: len(rows) for i, rows in zip(ids, orders)})
```

`asyncio` is already imported. The square brackets matter: Monty can run
ordinary Python generators, but unpacking a generator of tool calls into
`gather` can fail. To keep results even when one call fails, wrap each call
in `settle(...)` and check for exceptions before using the results.
Save mixed results with `await store("rows", rows)` before formatting
them. After `rows = await load("rows")`, check `isinstance(row, RuntimeError)`
to identify failed tool calls. The store preserves the error type and
message, not a traceback. Convert other exception types to plain data
before storing. For display, `json.dumps(rows, default=str)` converts
unsupported values to strings, but doesn't convert dictionary keys.

When resuming on a version older than 0.11.8, stored `RuntimeError` values
appear as `{"$runtime_error": "..."}` dictionaries instead of exceptions.

A failed script does not undo calls that already ran. If formatting fails,
load the saved results rather than repeating the calls.

## Reusing a small function in a live conversation

Each `exec_sandbox` call starts fresh. With canonical tool names and type
checking enabled, this explicit Python pattern works without a decorator:

```python
await store(
    "helper",
    """
def latest(rows):
    return max(rows, key=lambda row: row["day"])
""",
)
exec(await load("helper"))
latest([{"day": 1}, {"day": 2}])
```

In a later call, load the definition again before using its name:

```python
exec(await load("helper"))
latest([{"day": 3}, {"day": 4}])
```

`load` alone still returns text. To inspect it, use `print(await load("helper"))`.
Only run code you trust. The type checker can resolve the function when:

- The first statement saves **one** undecorated `def` or `async def` as a literal
  string under a literal key. Pass inputs explicitly. Omit annotations or
  use bare names like `list` rather than `list[dict]`. Defaults must be
  constants (e.g. `0` or `None`, not `-1` or `[]`). No other top-level code
  belongs in the string. For multiline Windows (CRLF) input use verbatim
  triple-quoted source without mixed escape sequences.
- `exec(await load("key"))` is the first statement of the calling cell or
  immediately follows that matching store. Don't use `exec` or `eval`
  elsewhere in the cell or inside the helper.

The checker uses the current tools and checks the caller before running it.
This compatibility path is limited to 8 KiB of definition and 64 KiB of cell
source. It doesn't infer functions from computed values, tool output or a
restored data store. After resuming, supply the literal definition again.
If checking fails, **nothing in that cell ran**, including the `store`.

### Inspecting session helpers

Open **F4 → 5 · MCP & PTC** in either Live view. Below `stored()`, **Helpers**
shows recognised functions for the active agent, with their signatures,
keys, revision IDs and author models when known. It hides bodies and default
values. In the example above, the key is `helper` and the function is `latest`.

- **Stored · not checked**: the literal was saved, but the checked reload
  path hasn't loaded this definition yet.
- **Checked · 1 reload**: the initial cell checked the helper, and a later
  cell reloaded it. The initial check doesn't count as reuse. A simple `load`
  or a failed type check doesn't count either. Multiple calls in one cell
  count as one load, even if the cell later fails. These are **not** invocation
  counts or a guarantee that the current tools still match.
- **Restored · source only**: a session checkpoint included this helper.
  You can inspect it, but checked reuse requires a fresh literal store.

Use `/helpers` at the terminal to list helpers. These commands don't run the
source or add it to a model request:

| Command | Result |
| --- | --- |
| `/helpers show latest` | Display the saved declaration. |
| `/helpers log [latest]` | Show saves and checked loads by sandbox cell and model. |
| `/helpers diff latest` | Compare with the previous declaration under this key. |
| `/helpers diff latest@abc123 latest@def456` | Compare two retained revisions. Use unique prefixes from the log. |
| `/helpers export [latest]` | Write one or all current helpers to a new private temporary directory. |

Use `name@revision` when names collide or to inspect an older revision. A
revision identifies both the key and the exact source. Export writes
`source.py.txt` and `manifest.json` under each revision and a metadata-only
`events.jsonl`. Source can contain secrets. Delete the snapshot when done;
fast-agent never imports it.

The inspector tracks up to 64 current helpers, 32 previous definitions and
256 recent events per agent. Only the current index travels with saved data;
history and counts start fresh on resume. Changing models doesn't start a new
session. `/clear` or a new session clears this view. Ordinary data, computed
strings and older checkpoints without the index aren't scanned for helpers.

## When to use Code Mode

Try `--ptc` for batches of lookups or large results you can filter in code.
Use `--ptc-search` to defer eligible definitions even for a small catalog,
or `--ptc-all` to include all stubs upfront. For a direct comparison, repeat
the task with `--no-ptc`.

Without a flag, fast-agent follows your [configuration and model defaults](../ref/config_file.md#programmatic-tool-calling-ptc).
To review a run afterwards, see [Agent Traces](agent-traces.md).
