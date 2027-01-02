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

## Native Windows (experimental)

Native Windows follows the same [model defaults](../ref/config_file.md#ptc-model-defaults)
as local POSIX. When PTC is active, the CLI shows a startup warning.
Use `fast-agent go --no-ptc` to switch to direct tools, including on resume.

PTC does not enable a shell. To let the agent run real commands in a
trusted project, start `fast-agent go --shell` from PowerShell.

Monty sees `/workspace` as its working directory. This is **not a mount**.
Python's `open()`, `pathlib` and `os.listdir()` cannot read or change host
files. Use the available file tools or shell instead. Those tools run with
their usual permissions and use the real working directory. For example,
a PowerShell tool can run `Get-ChildItem` and `Get-Content`. The virtual
path does **not** confine those commands to your project.

`store()` and `load()` work across calls and journal resumes. Keep PTC
enabled when resuming a session with saved values. Saved `@persist`
functions aren't supported on Windows.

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

## Passing file and script text

`exec_sandbox` can carry text alongside the Python program. This avoids
nesting another language's quotes, backslashes or Markdown fences inside
Python strings. The tool description shows **one** form for your model.
Both examples below send `print("hello")` followed by a newline to the
existing `write_text_file` function, when available. In both formats,
`literals` is a call-local `dict[str, str]`. Read `literals["src"]` in
Python. Looking up a key doesn't call a tool.

**Freeform tools (Astra, Sol, Terra and Luna).** Write all the Python first.
Put the text last, under a `# %% literal:name` header starting in column zero:

```python
await write_text_file(path="/app/main.py", content=literals["src"])
# %% literal:src
print("hello")
```

Each block ends at the next header or the end of the input. Newlines (including
CRLF), indentation, trailing spaces and a missing final newline are
preserved. The newline before the next header belongs to the preceding
block. A header at the end can give an empty string.

The exact column-zero prefix `# %% literal:` is reserved, even inside
Python strings. In a **text block**, add one extra leading backslash to
any line starting with that prefix, including lines that already have
backslashes before it. The decoder removes exactly one:

| Send in the block | Text received |
| --- | --- |
| `\# %% literal:x` | `# %% literal:x` |
| `\\# %% literal:x` | `\# %% literal:x` |
| `\# %% literal:` | `# %% literal:` |
| `\# %% literal:bad-name` | `# %% literal:bad-name` |

Ordinary file reads never interpret headers. A JSON fallback wrapping the
raw program in `input` uses the same block framing.

**JSON function tools.** Put an optional object of strings next to
`code`. Escape the text once for JSON. Keys are not Python variables:
use `literals['src']`, not `src`. There are no reserved lines in this form.

```json
{"code":"await write_text_file(path='/app/main.py', content=literals['src'])","literals":{"src":"print(\"hello\")\n"}}
```

Both forms accept up to 64 unique, case-sensitive names matching
`[A-Za-z_][A-Za-z0-9_]{0,63}` and 4 MiB of decoded UTF-8 text in total.
An invalid envelope is rejected before execution. A missing name during
execution raises `KeyError`: earlier effects are not undone. Passing
text separately doesn't grant file or shell access, or quote it for
another interpreter.

**Lifetime and history.** Text is available only in this call. Pass it to
a saved helper as an argument; use `store()` explicitly to keep a value.
The display separates Python from text by showing a line and byte count
per literal. Copying the Python omits the text. This isn't redaction: native arguments in history and
recorded traces can include the text. ATIF v2 keeps the arguments on the
action and only the program in `script_exec.source`.

`ptc.literal_blocks` defaults to `auto`: on for canonical PTC except on
Bedrock, whose fallback schemas cannot preserve this contract. If an
older session already assigned `literal` or `literals` to a helper or
tool, `auto` keeps the old names and disables literals. Explicit `"on"`
rejects a conflict. To opt out, use `PTC__LITERAL_BLOCKS=off` or:

```yaml
ptc:
  literal_blocks: "off"
```

This doesn't enable or disable PTC itself. With literals off, a fresh
freeform program treats marker lines as Python comments. The agent refuses
to replay a call with possible literal data as legacy Python.

## Reusing a small function in a session

### Calling a helper by name

`store()` saves a value. `@persist` saves a checked function that the same
agent can call by name across cells, including after a local session resume.
Use it for any operation you expect to repeat, such as picking the latest
record from each new batch of data.

With checked, canonical PTC on a local POSIX host, `@persist` is on by
default unless the model opts out. **F5 → Programmatic tools (PTC)** shows
whether it's available now. The model learns the syntax in the `exec_sandbox`
description; no new tool is added. To disable it, set
[`PTC__FUNCTION_PERSISTENCE=off`](../ref/config_file.md#programmatic-tool-calling-ptc)
or put this in `fast-agent.yaml`:

```yaml
ptc:
  function_persistence: "off"
```

For example, with `@persist` enabled:

```python
@persist
def latest(rows):
    return max(rows, key=lambda row: row["day"])


latest([{"day": 1}, {"day": 2}])
```

The result includes `Saved: latest(rows)` and the row for day 2. The next
cell can call `latest([{"day": 3}, {"day": 4}])` directly. Nothing in the
first cell is replayed. Each sandbox is still fresh: ordinary definitions,
variables and imports reset. Use `await` only for an `async def`.

- Put marked definitions first, before imports or statements. Pass data in
  arguments or call `await load("rows")` inside an async helper. Put extra
  imports inside the helper. Omit types or use bare built-ins, not `list[dict]`.
  Defaults must be literal scalars. Don't embed secrets in source.
- `await helpers()` lists signatures, revisions, direct dependencies and
  readiness. `await helper_source("latest")` returns the editable declaration.
  Re-declare it with `@persist` to replace it. `await forget_helper("latest")`
  removes it from the next cell onward without affecting stored data. You can
  reuse the name for a helper, but a new tool can't take it in this session,
  even after a restart.
- Changes commit together on success. An uncaught error keeps previous
  revisions, **not** a rollback of tool actions or `store` writes. A checked
  declaration never calls its body unless the submitted code calls it.
- Helpers may depend on other helpers, but not in cycles. If one changes,
  re-declare its dependents to accept the new revision. A changed or missing
  tool blocks affected helpers. Normal tool permissions still apply.
- Each agent can save 32 active helpers, up to 8 KiB per definition and
  64 KiB total, with 256 distinct names over a session. Use a public ASCII
  name, at most 64 characters, distinct from sandbox and tool names.
- Compaction and compatible model changes keep the working copy. On a
  different provider it is dormant. `/clear`, a new session or another agent
  starts with no helpers.

### Resuming a saved helper

With session history enabled, restart in the same workspace and run
`fast-agent go --resume <session-id>`. With `@persist` still enabled, the
same agent can use the helper from the example in its first cell:

```python
latest([{"day": 5}, {"day": 6}])  # returns {"day": 6}
```

Resume restores definitions, not the interpreter. It runs no saved code.
The next call checks the helper and caller against current tools and permissions.
An explicit session fork gets its own copy. Editing or forgetting `latest` in
the fork doesn't change the original.

Source is saved as plain text in the agent's PTC checkpoint, separate from
`store()` keys. fast-agent verifies the definitions against a private local key
in `$XDG_STATE_HOME/fast-agent/ptc-checkpoint.key` (by default,
`~/.local/state/fast-agent/ptc-checkpoint.key`). This detects edits and copies
to other sessions, not changes by a process with access to the key. If verification
fails, fast-agent warns and keeps valid stored data. A transcript, raw data
import or older checkpoint without definitions cannot install helpers.
Re-declare a trusted definition with `@persist` to save it.

### Explicit reload (also works with persistence off)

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

In the sandbox, `await forget("rows")` removes just that key and frees its
space immediately. It returns `True` if the key existed, `False` otherwise.
Like `store()`, it takes effect even if the cell later fails. It leaves a
same-named `@persist` helper alone; use `await forget_helper("rows")` for that.

### Inspecting session helpers

Open **F4 → 5 · MCP & PTC** in either Live view. Below `stored()`, **Helpers**
shows recognised functions for the active agent, with their signatures,
keys, revision IDs and author models when known. It hides bodies and default
values. In the example above, the key is `helper` and the function is `latest`.

- **Native · callable**: call the helper by name. **Stale** means a saved
  dependency changed; **blocked** means a required capability or dependency
  is unavailable. `calls 5 · 2 later cells` means this revision's body ran
  five times in total, with calls in two distinct cells after the save.
  A loop can add many calls in one cell. Skipped branches and unawaited
  coroutines don't count. Entering the body counts even if the cell fails.
  `—` means unknown and `≥` marks a lower bound after an interrupted reading.
- **Stored · not checked**: the literal was saved, but the checked reload
  path hasn't loaded this definition yet.
- **Checked · 1 reload**: the initial cell checked the helper, and a later
  cell reloaded it. The initial check doesn't count as reuse. A simple `load`
  or a failed type check doesn't count either. Multiple calls in one cell
  count as one load, even if the cell later fails. These are **not** invocation
  counts or a guarantee that the current tools still match.
- **Restored · source only**: this is a `store()` literal, not a native
  `@persist` definition. You can inspect it, but checked reload requires a
  fresh literal store.

Use `/helpers` at the terminal to open the interactive helpers sheet (browse
syntax-highlighted Python source, unified diffs, activity logs, copy with
`ctrl+y`, or export with `ctrl+e`; you can also jump there from `/tools` with
`ctrl+o`). These commands don't run the source or add it to a model request:

| Command | Result |
| --- | --- |
| `/helpers list` | Print a plain transcript listing of saved helpers. |
| `/helpers show latest` | Display the syntax-highlighted saved declaration. |
| `/helpers log [latest]` | Show saves, edits, removals, body entries and checked reloads by cell and model. |
| `/helpers diff latest` | Compare with the previous saved declaration. |
| `/helpers diff latest@abc123 latest@def456` | Compare two retained revisions. Use unique prefixes from the log. |
| `/helpers export [latest]` | Write one or all current helpers to a new private temporary directory. |

Use `name@revision` when names collide or to inspect an older revision. A
stored revision identifies the key and source. A native revision identifies
the source and its bindings. Export writes
`source.py.txt` and `manifest.json` under each revision and a metadata-only
`events.jsonl`. Source can contain secrets. Delete the snapshot when done;
fast-agent never imports it.

The inspector tracks up to 64 current stored helpers in addition to the native
working copy. Each group retains up to 32 previous definitions and 256 recent
events per agent. On resume, native helpers keep their current revisions,
authors and call totals. The log starts with restoration events; previous
revisions and diffs aren't saved. Stored literals keep their index, not their
checked reload counts. Ordinary data and older checkpoints aren't scanned for
helpers.

## When to use Code Mode

Code Mode is on by default on supported local POSIX and Windows systems, with a few
[model exceptions](../ref/config_file.md#ptc-model-defaults). It works well
for batches of lookups or large results you can filter in code.
Use `--ptc-search` to defer eligible definitions even for a small catalog,
or `--ptc-all` to include all stubs upfront. For a direct comparison, repeat
the task with `--no-ptc`.

Without a flag, fast-agent follows your [configuration and model defaults](../ref/config_file.md#programmatic-tool-calling-ptc).
To review a run afterwards, see [Agent Traces](agent-traces.md).
