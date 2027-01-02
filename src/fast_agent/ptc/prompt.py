"""Model-facing prompt text and base Monty prelude for the ``exec_sandbox`` code tool.

Separating the tool description templates and base prelude from ``runtime.py`` keeps everything
the model sees readable in one place, while ``output.py`` holds the optional sync prelude helpers.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from fast_agent.ptc.builtin_docs import MEDIA_FORMATS_META, SHELL_NAME_META, shell_dialect
from fast_agent.ptc.output import SLICE_FILE_NOTE, PtcOutputGuidance, shell_output_note, show_note
from fast_agent.ptc.stubs import SANDBOX_MODULES
from fast_agent.ptc.vocabulary import PTC_SHELL_FUNCTION
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.utils.tool_names import POLL_PROCESS_TOOL_NAME, PROCESS_TOOL_NAME

if TYPE_CHECKING:
    from fast_agent.ptc.catalog import PtcCatalog

PTC_TOOL_NAME = "exec_sandbox"

PTC_BATCHING_INSTRUCTION_TEMPLATE = (
    "Batch independent searches, file reads, and other read-only work in one `{tool}` "
    "invocation. Use `asyncio.gather` for independent async calls, not synchronous file "
    "reads. Inspect every result; use `settle()` when each result must be collected despite "
    "individual failures. Keep dependent steps, approvals, and potentially conflicting "
    "mutations sequential."
)
PTC_BATCHING_INSTRUCTION = PTC_BATCHING_INSTRUCTION_TEMPLATE.format(tool=PTC_TOOL_NAME)

# Helpers defined in every sandbox session before model code runs. Common data/async
# modules are pre-imported because models routinely use them without importing in fresh runs.
_PREIMPORTS = "asyncio, collections, csv, datetime, itertools, json, math, os, pathlib, re"
# ptc-vocab-v0: preserve the comparison arm's prompt and runtime.
PREIMPORTED_MODULES = frozenset(_PREIMPORTS.split(", "))
_PROFILE_PREIMPORTS = "asyncio, collections, datetime, itertools, json, math, os, pathlib, re"


def base_prelude(*, canonical: bool) -> str:
    return f"""\
import {_PREIMPORTS if canonical else _PROFILE_PREIMPORTS}


async def settle(awaitable):
    try:
        return await awaitable
    except Exception as exc:
        return exc
"""


# The system prompt carries the batching guidance (PTC_BATCHING_INSTRUCTION); the description
# says what the sandbox is, how to call functions and what comes back. Keep every claim here
# checked against Monty: models act on it literally.
_INSTRUCTIONS = """\
Run code in Monty, a restricted Python 3.15 interpreter separate from the machine's Python. \
{output_note}
{input_note}\
{functions_note}\
{search_note}\
- Gather independent calls: `a, b = await asyncio.gather(f(x=1), g(y=2))`.{settle_note}
{shell_batch_note}\
{shell_output_note}\
- Use structured results directly. Text is `str` unless it parses as a JSON object or array. \
Multiple unstructured blocks give a list, none give `None`. \
Call failures raise `RuntimeError`{shell_exit_note}.
{shared_note}\
- Pre-imported: {preimports}.
- Sandbox imports: {modules}. Partial APIs (no `pydantic.BaseModel`); no external packages. \
`os.environ` and `os.getenv()` see only allowlisted variables{home}. Unsupported: \
subclassing built-ins (except `object` and `type`), `async with`, `async for`, `except*`.
{quoting_note}\
{shell_python_note}\
{create_note}\
{io_note}\
{iteration_note}\
{attach_media_note}\
- Include `{{"media_id": ...}}` handles in the final expression to see media. \
Printing handles does not attach them. Structured results with media look like \
`{{"structured_content": ..., "content": [...]}}`.
- {store_note}{type_check_note} Runtime errors leave earlier side effects intact; don't repeat them.{persist_note}
{helpers}\
"""

_OUTPUT_NOTE = (
    "Output is limited to about {output_limit}, including `print()` and the final expression. "
    "Long output is truncated in the middle. Assign results to variables to suppress output."
)
_HELPERS = """
Predefined helpers:
{show_note}\
{slice_note}\
- `await settle(awaitable)` returns the result or exception. To collect all results, use \
`await asyncio.gather(*[settle(f(x=x)) for x in xs])` (`return_exceptions=` is unsupported).
"""

_FUNCTIONS_BLOCK = """
Available functions:
```python
{stubs}```
"""
_SEARCH_NOTE = (
    "- More functions are searchable on demand: "
    '`print(await search_tools(query="operation object"))` for signatures. Skip if known.\n'
)
SEARCH_EXAMPLE_CALL = 'await search_tools(query="...")'
_FREEFORM_INPUT_NOTE = "FREEFORM: send raw Python, not JSON or markdown fences.\n"
# The sandbox callables are always "functions"; "tool" means only something the model can call
# directly (the code tool, or a function also exposed as a direct tool). Models act on "tool"
# by emitting a direct tool call, so the wording must not blur the two.
_FUNCTIONS_NOTE = (
    '- Call functions{only_code} as `r = await name(arg="value")` (no import). '
    "Use keywords after `*`. Omit unused optional arguments (`= ...`); pass `None` only if allowed. "
    "Replace `...` in examples with a value. {mapping}\n"
)
_TOOL_MAPPING = "If told to use a tool of the same name, e.g. `{tool}`, call `{call}` here."
_FUNCTION_MAPPING = "If told to use a tool exposed here, call the corresponding Python function."
_SHELL_BATCH_NOTE = (
    "- Run independent shell commands as gathered `{function}` calls, not with `;` or `&&`: "
    "`rs = await asyncio.gather(*[{function}(command=c) for c in cmds])`.\n"
)
_SHELL_EXIT_NOTE = "; nonzero shell exits don't raise. Check `r['exit_code']` or pass `check=True`"
# Running the machine's Python from a file avoids a heredoc inside a string inside a shell call.
_SHELL_PYTHON_NOTE = (
    "- For other modules{examples} or heavy computation, save a script and run it with "
    "`{call_python}` or the project's Python command.\n"
)
_DIRECT_SHELL_PYTHON_NOTE = (
    "- For other modules{examples}, packages or heavy computation, run a script with the machine's "
    "`python3` or the project's Python command using the `{tool}` tool.\n"
)
_SHARED_NOTE = (
    "- {functions} can also be called directly as tools: directly for a one-off step{quoting}; "
    "from code for several steps or to "
    "process results.\n"
)
_IO_NOTE = "- Sandbox Python has no direct access to files, commands or the network.{how}\n"
_CREATE_NOTE = (
    "- For create-if-absent text files, use `{editor}` without `old_string` (never overwrites). "
    'Use `open(path, "w")` only for intentional overwrites; `open(path, "x")` is unsupported.\n'
)
_FILES_NOTE = (
    "- Files are the machine's real files, relative to the working directory. "
    "Use `open()`, `pathlib.Path` and `os` for {access}.{slice_note}{commands}\n"
)
_READ_LIMITS_NOTE = (
    "- A read loads the whole file (at most {binary} binary or {text} text), even for `read(n)` "
    "or `seek()`.{advice}\n"
)
_READ_LIMITS_ADVICE = " For larger or binary files, use {commands} via `{shell}`."
_COMMANDS_NOTE = " Use functions for commands and network access."
_TYPE_CHECK_NOTE = " Type-check failures prevent execution."
_DATA_NOTE = (
    'Persist data with `await store("rows", rows)` then `rows = await load("rows")`. '
    "`store` preserves `RuntimeError` from `settle`; for display use `json.dumps(rows, default=str)`."
)
_STORE_NOTE = (
    "Each run starts in a fresh sandbox; variables, functions and imports reset. " + _DATA_NOTE
)
_SESSION_NOTE = (
    "Each cell starts fresh; variables, imports and ordinary definitions reset. " + _DATA_NOTE
)
_PERSIST_LEAD = (
    "For repeated work (e.g. searches, file reads or data transforms), "
    "use @persist early and reuse the helper.\n"
)
_PERSIST_NOTE = (
    "\n- For repeated work, start the cell with `@persist` on its own line above `def` or "
    "`async def`. Pass inputs explicitly; no captured variables. Omit annotations or use "
    "bare built-ins. Call by name now and, after success, in later cells here. Await only "
    "async helpers. Re-declare to replace; skip one-offs."
)
# ptc-vocab-v0: keep the profile comparison arm unchanged.
_PROFILE_OUTPUT_NOTE = (
    "`print()` and the final expression share about {output_limit}. "
    "Long output loses its middle; summarize."
)
_PROFILE_SETTLE_NOTE = (
    " Collect exceptions with predefined `settle`: "
    "`await asyncio.gather(*[settle(f(x=x)) for x in xs])` (`return_exceptions=` is unsupported)."
)
_PROFILE_SLICE_NOTE = (
    " `print(slice_file(path, start=1, end=None))` (predefined, no `await`) shows numbered lines "
    "(1-based, inclusive) with a header."
)
_PROFILE_STORE_NOTE = (
    "Each run starts in a fresh sandbox; variables, functions and imports do not carry over. "
    'Use `await store("rows", rows)` then `rows = await load("rows")` in a later run. '
    "`await stored()` lists saved keys and sizes."
)


def _functions_note(catalog: PtcCatalog) -> str:
    if shell := catalog.shell_function:
        mapping = _TOOL_MAPPING.format(tool=shell.tool_name, call=shell.example_call())
    elif catalog.upfront or catalog.search_active:
        mapping = _FUNCTION_MAPPING
    else:
        return ""
    return _FUNCTIONS_NOTE.format(
        only_code="" if catalog.shared_functions else " only in code",
        mapping=mapping,
    )


def _shell_output_note(
    catalog: PtcCatalog,
    *,
    output_guidance: PtcOutputGuidance,
    canonical: bool,
) -> str:
    shell = catalog.shell_function
    if output_guidance == "off" or shell is None:
        return ""
    wait, read = None, None
    for function in catalog.upfront:
        name = function.tool_name.casefold()
        if name == PROCESS_TOOL_NAME:
            wait = f"await {function.python_name}(action='wait', process_id=r['process_id'])"
            read = (
                f"await {function.python_name}(action='read_output', process_id=..., query='error')"
            )
            break
        if name == POLL_PROCESS_TOOL_NAME:
            wait = f"await {function.python_name}(process_id=r['process_id'])"
            break
    return shell_output_note(
        profile_guidance=None if canonical else output_guidance,
        call=shell.example_call(),
        wait=wait,
        read=read,
    )


def _shell_dialect(catalog: PtcCatalog) -> str | None:
    if shell := catalog.shell_function:
        name = (catalog.tools[shell.tool_name].meta or {}).get(SHELL_NAME_META)
        return shell_dialect(name) if isinstance(name, str) else None
    return None


def python_example(catalog: PtcCatalog) -> str:
    shell = catalog.shell_function
    assert shell is not None
    python = "python" if _shell_dialect(catalog) in {"pwsh", "powershell", "cmd"} else "python3"
    return f'await {shell.python_name}(command="{python} script.py")'


def _shell_python_note(
    catalog: PtcCatalog, *, direct_shell_tool: str | None, canonical: bool
) -> str:
    examples = " (e.g. `struct`, `sqlite3`, `subprocess`)" if canonical else ""
    if catalog.shell_function is not None:
        return _SHELL_PYTHON_NOTE.format(examples=examples, call_python=python_example(catalog))
    if direct_shell_tool is not None:
        return _DIRECT_SHELL_PYTHON_NOTE.format(examples=examples, tool=direct_shell_tool)
    return ""


def _io_note(catalog: PtcCatalog, *, file_read: bool, file_write: bool, canonical: bool) -> str:
    shell = catalog.shell_function
    if not (file_read or file_write):
        if shell:
            how = f" Use functions instead, e.g. `r = {shell.example_call()}`."
        elif catalog.search_active:
            how = " Find available functions with `search_tools`."
        elif catalog.upfront:
            how = " Use the available functions instead."
        else:
            how = ""
        return _IO_NOTE.format(how=how)

    if file_read and file_write:
        access = "reading and writing"
    else:
        access = "reading only" if file_read else "writing only"
    note = _FILES_NOTE.format(
        access=access,
        slice_note=_PROFILE_SLICE_NOTE if file_read and not canonical else "",
        commands=_COMMANDS_NOTE if shell else "",
    )
    if not file_read:
        return note

    from fast_agent.ptc.files import MAX_BINARY_READ_BYTES, MAX_TEXT_READ_BYTES, format_size

    match _shell_dialect(catalog):
        case "pwsh" | "powershell":
            commands = "`Get-Content -TotalCount` or `Format-Hex`"
        case "cmd":
            commands = "a Python script"
        case _:
            commands = "`head -c` or `xxd`"
    return note + _READ_LIMITS_NOTE.format(
        binary=format_size(MAX_BINARY_READ_BYTES),
        text=format_size(MAX_TEXT_READ_BYTES),
        advice=_READ_LIMITS_ADVICE.format(shell=shell.python_name, commands=commands)
        if shell
        else "",
    )


def literal_example(
    writer: str | None, *, freeform: bool, shell: str | None = None, show: bool = False
) -> str:
    """One complete exec_sandbox input, also used to recover from a direct write."""
    access = "literals['src']"
    if shell:
        call = f"await {shell}(command={access})"
        program = f"print(show({call}))" if show else f"print({call})"
        text = "printf '%s\\n' \"first line\"\nprintf '%s\\n' 'C:\\tmp\\demo'\n"
    else:
        program = (
            f"await {writer}(path='/app/main.py', content={access})"
            if writer
            else f"text = {access}"
        )
        text = 'print("hello")\n'
    if freeform:
        return f"{program}\n# %% literal:src\n{text}"
    return json.dumps({"code": program, "literals": {"src": text}}, separators=(",", ":"))


def _input_note(catalog: PtcCatalog, *, freeform: bool, guidance: str, show: bool) -> str:
    prefix = _FREEFORM_INPUT_NOTE if freeform else ""
    if not catalog.literal_blocks:
        return prefix
    shell = catalog.shell_function
    use_shell = (
        guidance != "file"
        and shell is not None
        and shell.python_name == catalog.builtin_function_name(PTC_SHELL_FUNCTION)
        and _shell_dialect(catalog) in {"bash", "sh", "dash", "ksh", "zsh"}
    )
    example = literal_example(
        catalog.literal_writer,
        freeform=freeform,
        shell=shell.python_name if use_shell and shell else None,
        show=show,
    )
    if guidance in ("multiline", "multiline_edit") and use_shell:
        rule = "- For EVERY multiline argument, including shell commands, file contents and edits, use "
        if freeform:
            # The same value can arrive as native custom text or a function's input string.
            return (
                "Send one raw input string. Start with Python, not JSON or a Markdown fence.\n"
                f"{rule}`literals['src']` in Python. Never embed multiline text in a Python string. "
                "Keep short one-line arguments inline. Write all Python first. Put raw text last "
                "under `# %% literal:src` at column zero, one block per name for this call only. "
                "No wrapping quotes or fences. In data, add one extra leading backslash to lines "
                "starting with zero or more backslashes then `# %% literal:`.\n"
                f"{example}"
            )
        if guidance == "multiline_edit" and (
            editor := catalog.builtin_function_name(EDIT_FILE_TOOL_NAME)
        ):
            edit = json.dumps(
                {
                    "code": (
                        f"await {editor}(path='/app/site.ini', old_string=literals['before'], "
                        "new_string=literals['after'])"
                    ),
                    "literals": {"before": "[site]\nport=8000", "after": "[site]\nport=8080"},
                },
                separators=(",", ":"),
            )
            example += f"\nEdit example arguments:\n{edit}"
        return (
            f"{rule}a named entry in `literals`. Do not put multiline text inside a Python string. "
            "Read `literals['src']`, never bare `src`. Keep short one-line arguments inline. "
            "Use JSON strings inside the map; do not stringify the map itself. Example arguments:\n"
            f"{example}\n"
        )
    if freeform:
        return (
            f"{prefix}"
            "- For files or scripts use `literals['src']` in Python. Put raw text LAST under "
            "`# %% literal:src` at column zero, one block per name, for this call only. "
            "No wrapping quotes or fences. In data, if a line starts with zero or more "
            "backslashes then `# %% literal:`, add one extra leading backslash (removed).\n"
            f"{example}"
        )
    return (
        "- For file contents, scripts or other multiline text, use `literals` beside `code` "
        "for this call only. Read as `literals['src']`, NOT `src`:\n"
        f"{example}\n"
    )


def render_instructions(
    catalog: PtcCatalog,
    *,
    output_guidance: PtcOutputGuidance,
    result_byte_limit: int,
    file_read: bool,
    file_write: bool,
    freeform: bool,
    canonical: bool,
    direct_shell_tool: str | None,
    type_check: bool,
    literal_guidance: str = "file",
    session_helpers: bool = False,
) -> str:
    """Render the prose instructions section of ``exec_sandbox``."""
    upfront_names = {function.python_name for function in catalog.upfront}
    shared = ", ".join(f"`{name}`" for name in catalog.shared_functions if name in upfront_names)
    shell = catalog.shell_function
    attach = catalog.attach_media_function
    editor = catalog.builtin_function_name(EDIT_FILE_TOOL_NAME) if canonical else None
    lead = _PERSIST_LEAD if session_helpers else ""
    return lead + _INSTRUCTIONS.format(
        modules=", ".join(sorted(SANDBOX_MODULES | {"os.path"})),
        preimports=_PREIMPORTS if canonical else _PROFILE_PREIMPORTS,
        home=" and `HOME`" if file_read else "",
        output_note=(_OUTPUT_NOTE if canonical else _PROFILE_OUTPUT_NOTE).format(
            output_limit=f"{max(1, round(result_byte_limit / 1000))} KB",
        ),
        settle_note="" if canonical else _PROFILE_SETTLE_NOTE,
        attach_media_note=(
            f"- Inside `{PTC_TOOL_NAME}`, `await {attach}(source=...)` automatically stages media "
            "for your next turn. It returns a receipt, not a media handle. No need to print or "
            "return it.\n"
            if attach in upfront_names
            and MEDIA_FORMATS_META
            not in (catalog.tools[catalog.functions[attach].tool_name].meta or {})
            else ""
        ),
        shell_exit_note=_SHELL_EXIT_NOTE if shell else "",
        functions_note=_functions_note(catalog),
        search_note=_SEARCH_NOTE if catalog.search_active else "",
        create_note=_CREATE_NOTE.format(editor=editor)
        if file_write and editor in upfront_names
        else "",
        io_note=_io_note(catalog, file_read=file_read, file_write=file_write, canonical=canonical),
        iteration_note=(
            "- Keep file I/O out of generator expressions. Use `f.readlines()` before "
            "`enumerate` or `zip`.\n"
            if canonical and file_read
            else ""
        ),
        shell_python_note=_shell_python_note(
            catalog, direct_shell_tool=direct_shell_tool, canonical=canonical
        ),
        shell_output_note=_shell_output_note(
            catalog, output_guidance=output_guidance, canonical=canonical
        ),
        helpers=_HELPERS.format(
            show_note=show_note(output_guidance) if shell else "",
            slice_note=SLICE_FILE_NOTE if file_read else "",
        )
        if canonical
        else "",
        shell_batch_note=_SHELL_BATCH_NOTE.format(function=shell.python_name) if shell else "",
        shared_note=_SHARED_NOTE.format(
            functions=shared,
            quoting=""
            if catalog.literal_blocks
            else ", especially with quotes, heredocs or source code",
        )
        if shared
        else "",
        input_note=_input_note(
            catalog,
            freeform=freeform,
            guidance=literal_guidance,
            show=output_guidance != "off",
        ),
        quoting_note=""
        if catalog.literal_blocks
        else "- Use Python quotes, not backticks or nested triple quotes.\n",
        persist_note=_PERSIST_NOTE if session_helpers else "",
        store_note=_SESSION_NOTE
        if session_helpers
        else _STORE_NOTE
        if canonical
        else _PROFILE_STORE_NOTE,
        type_check_note=_TYPE_CHECK_NOTE if type_check else "",
    )


def render_tool_description(instructions: str, *, stubs: str) -> str:
    """Append the ``Available functions:`` stub block to ``instructions``."""
    return instructions + _FUNCTIONS_BLOCK.format(stubs=f"{stubs}\n")
