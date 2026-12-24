"""Model-facing prompt text and base Monty prelude for the ``exec_sandbox`` code tool.

Separating the tool description templates and base prelude from ``runtime.py`` keeps everything
the model sees readable in one place, while ``output.py`` holds the optional sync prelude helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.ptc.builtin_docs import MEDIA_FORMATS_META, SHELL_NAME_META, shell_dialect
from fast_agent.ptc.output import SLICE_FILE_NOTE, PtcOutputGuidance, shell_output_note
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
BASE_PRELUDE = """\
import asyncio
import collections
import datetime
import itertools
import json
import math
import os
import pathlib
import re


_builtin_sorted = sorted


def sorted(iterable, /, *, key=None, reverse=False):
    items = list(iterable)
    if key is None and items and all(isinstance(item, pathlib.Path) for item in items):
        return _builtin_sorted(items, key=lambda p: p.parts, reverse=reverse)
    return _builtin_sorted(items, key=key, reverse=reverse)


_builtin_next = next


def next(iterator, *default):
    if isinstance(iterator, list):
        iterator = iter(iterator)
    return _builtin_next(iterator, *default)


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
Run a Python script in a sandbox: a restricted Python 3.14 interpreter (Monty), separate from \
the machine's Python. Use `print()` or the final expression for text output \
(capped at about {output_limit}; longer output loses its middle): compute counts, sorts, \
filters, and compact per-item summaries in code rather than printing raw dumps.{final_call_note}
{input_note}\
- Sandbox Python: the only importable modules are annotationlib, asyncio, base64, binascii, bisect, \
collections, colorsys, copy, csv, dataclasses, datetime, decimal, fnmatch, functools, hashlib, \
itertools, json, keyword, math, os, os.path, pathlib, posixpath, random, re, stat, statistics, sys, time, \
tomllib, typing and unicodedata. No other standard library (difflib, heapq, io, string, struct, \
subprocess, ...), no packages. Module APIs are partial. `os.environ` and `os.getenv()` see only allowlisted variables. \
Unsupported syntax: `super()`, \
subclassing built-ins (except `object`), `@staticmethod`/`@classmethod`/`@property`, `yield`, \
`del`, `async with`/`async for`, `except*`.
- Python string syntax only: use `'...'`, `"..."`, or `'''...'''`/`\"\"\"...\"\"\"`, never \
backticks (`` `...` ``); avoid nesting the same triple-quote delimiter inside a string \
(write multi-line scripts to a file instead of embedding heredocs).
{shell_python_note}\
{functions_note}\
{search_note}\
- Independent calls can run concurrently: `a, b = await asyncio.gather(f(x=1), g(y=2))` \
(asyncio, collections, datetime, itertools, json, math, os, pathlib and re are pre-imported). `settle(aw)` returns an exception instead of raising, so \
`await asyncio.gather(*[settle(f(x=x)) for x in xs])` collects every result \
(`return_exceptions=` is unsupported).
{shell_batch_note}\
{shell_output_note}\
{create_note}\
{io_note}\
{shared_note}\
- Use structured results directly. Text is `str` unless it parses as a JSON object or array. \
Multiple unstructured blocks give a list, none give `None`. \
Call failures raise `RuntimeError`{shell_exit_note}.
{attach_media_note}\
- If a function returns `{{"media_id": ...}}` handles for images, audio or binary resources, \
include those handles in the final expression to see the media. Printing handles does not \
attach them. A structured result with such blocks is `{{"structured_content": ..., "content": [...]}}`.
- {store_note}{type_check_note} Runtime errors do not undo earlier side effects.
"""

_FUNCTIONS_BLOCK = """
Available functions:
```python
{stubs}```
"""
_SEARCH_NOTE = (
    "- Additional functions are searchable on demand: "
    '`print(await search_tools(query="operation object"))` to inspect signatures, then call '
    "them in the next run. If you know the signature, call it in code without searching.\n"
)
SEARCH_EXAMPLE_CALL = 'await search_tools(query="...")'
_FREEFORM_INPUT_NOTE = (
    "This is a FREEFORM tool: send the Python source itself, not JSON, quotes or markdown fences.\n"
)
# The sandbox callables are always "functions"; "tool" means only something the model can call
# directly (the code tool, or a function also exposed as a direct tool). Models act on "tool"
# by emitting a direct tool call, so the wording must not blur the two.
_FUNCTIONS_NOTE = (
    "- The functions below are defined in the sandbox{only_code}. Call them as "
    '`r = await name(arg="value")` (no import). After `*`, use keyword arguments only. '
    "In signatures `= ...` means optional; in examples replace `...` with a value. "
    "Pass `None` only where the type allows it. Where other instructions "
    "{mapping}\n"
)
_TOOL_MAPPING = (
    'say to use a tool of the same name (e.g. "use the `{tool}` tool"), call `{call}` here.'
)
_FUNCTION_MAPPING = "name a tool exposed here, call its corresponding Python function."
_SHELL_BATCH_NOTE = (
    "- Run independent shell commands as separate gathered `{function}` calls rather than "
    "chained with `;` or `&&`, so each keeps its own stdout, stderr and exit_code: "
    "`cmds = [...]` then `rs = await asyncio.gather(*[{function}(command=c) for c in cmds])`.\n"
)
_SHELL_EXIT_NOTE = (
    "; a shell command that exits non-zero does not raise: check `r['exit_code']`, or pass "
    "`check=True`"
)
# Running the machine's Python from a file avoids a heredoc inside a string inside a shell call.
_SHELL_PYTHON_NOTE = (
    "- For other modules, packages or heavy computation, use the machine's Python: write the "
    "script to a file, then run it with `{call_python}` or the project's Python command.\n"
)
_DIRECT_SHELL_PYTHON_NOTE = (
    "- For other modules, packages or heavy computation, run a script with the machine's "
    "`python3` or the project's Python command using the `{tool}` tool.\n"
)
_SHARED_NOTE = (
    "- {functions} can also be called directly as tools: directly for a one-off step, "
    "especially with quotes, heredocs or source code; from code for several steps or to "
    "process results.\n"
)
_IO_NOTE = "- Sandbox Python has no direct access to files, commands or the network.{how}\n"
_CREATE_NOTE = (
    "- For create-if-absent text files, use `{editor}` without `old_string`; "
    'sandbox `open(path, "x")` is unsupported.\n'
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
# Each run gets a fresh sandbox; the store is the only state that carries between runs.
_STORE_NOTE = (
    "Each run starts in a fresh sandbox; variables, functions and imports reset. "
    'Persist data with `await store("rows", rows)` then `rows = await load("rows")`.'
)
# ptc-vocab-v0: keep the profile comparison arm unchanged.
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
        only_code="" if catalog.shared_functions else ", and code is the only way to call them",
        mapping=mapping,
    )


def _shell_output_note(
    catalog: PtcCatalog,
    *,
    output_guidance: PtcOutputGuidance,
    result_byte_limit: int,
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
        output_guidance,
        call=shell.example_call(),
        result_byte_limit=result_byte_limit,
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


def _shell_python_note(catalog: PtcCatalog, *, direct_shell_tool: str | None) -> str:
    if catalog.shell_function is not None:
        return _SHELL_PYTHON_NOTE.format(call_python=python_example(catalog))
    if direct_shell_tool is not None:
        return _DIRECT_SHELL_PYTHON_NOTE.format(tool=direct_shell_tool)
    return ""


def _io_note(catalog: PtcCatalog, *, file_read: bool, file_write: bool) -> str:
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
        access = "reading and writing (`os.listdir`, `os.walk`, `os.path.exists`, `os.makedirs`)"
    else:
        access = "reading only" if file_read else "writing only"
    note = _FILES_NOTE.format(
        access=access,
        slice_note=SLICE_FILE_NOTE if file_read else "",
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
            commands = "commands such as `head -c` or `xxd`"
    return note + _READ_LIMITS_NOTE.format(
        binary=format_size(MAX_BINARY_READ_BYTES),
        text=format_size(MAX_TEXT_READ_BYTES),
        advice=_READ_LIMITS_ADVICE.format(shell=shell.python_name, commands=commands)
        if shell
        else "",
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
) -> str:
    """Render the prose instructions section of ``exec_sandbox``."""
    upfront_names = {function.python_name for function in catalog.upfront}
    shared = ", ".join(f"`{name}`" for name in catalog.shared_functions if name in upfront_names)
    shell = catalog.shell_function
    attach = catalog.attach_media_function
    editor = catalog.builtin_function_name(EDIT_FILE_TOOL_NAME) if canonical else None
    return _INSTRUCTIONS.format(
        final_call_note=(
            " Assign the final call's result to a variable to suppress its output."
            if canonical
            else ""
        ),
        attach_media_note=(
            f"- Inside `{PTC_TOOL_NAME}`, `await {attach}(source=...)` automatically stages media "
            "for your next turn. It returns a receipt, not a media handle. No need to print or "
            "return it.\n"
            if attach in upfront_names
            and MEDIA_FORMATS_META
            not in (catalog.tools[catalog.functions[attach].tool_name].meta or {})
            else ""
        ),
        output_limit=f"{max(1, round(result_byte_limit / 1000))} KB",
        shell_exit_note=_SHELL_EXIT_NOTE if shell else "",
        functions_note=_functions_note(catalog),
        search_note=_SEARCH_NOTE if catalog.search_active else "",
        create_note=_CREATE_NOTE.format(editor=editor) if editor in upfront_names else "",
        io_note=_io_note(catalog, file_read=file_read, file_write=file_write),
        shell_python_note=_shell_python_note(catalog, direct_shell_tool=direct_shell_tool),
        shell_output_note=_shell_output_note(
            catalog,
            output_guidance=output_guidance,
            result_byte_limit=result_byte_limit,
        ),
        shell_batch_note=_SHELL_BATCH_NOTE.format(function=shell.python_name) if shell else "",
        shared_note=_SHARED_NOTE.format(functions=shared) if shared else "",
        input_note=_FREEFORM_INPUT_NOTE if freeform else "",
        store_note=_STORE_NOTE if canonical else _PROFILE_STORE_NOTE,
        type_check_note=_TYPE_CHECK_NOTE if type_check else "",
    )


def render_tool_description(instructions: str, *, stubs: str) -> str:
    """Append the ``Available functions:`` stub block to ``instructions``."""
    return instructions + _FUNCTIONS_BLOCK.format(stubs=f"{stubs}\n")
