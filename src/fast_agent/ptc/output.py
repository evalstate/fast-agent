"""Sandbox prelude helpers and shell/file output guidance for the code tool.

Each :class:`SandboxHelper` bundles a sync Python helper injected into Monty before model code
runs: its reserved global ``names``, its Monty type-checker ``stubs``, and its ``prelude`` source.
Because they are plain Python in the sandbox session (not host functions), they cost no tool calls.
"""

from dataclasses import dataclass
from typing import Literal

PtcOutputGuidance = Literal["off", "print", "helpers"]
"""``print`` explains what to print, with ``show(r)`` as a shortcut; ``helpers`` leads with
``show(r)``; ``off`` adds neither the guidance nor ``show``."""


@dataclass(frozen=True, slots=True)
class SandboxHelper:
    """A sync Python helper bundle injected into the Monty prelude."""

    names: frozenset[str]
    stubs: str
    prelude: str


# On a text decode failure (UnicodeDecodeError is a ValueError), retry in binary mode
# so we can replace invalid bytes without requiring errors= support from open().
SLICE_FILE_HELPER = SandboxHelper(
    names=frozenset({"slice_file"}),
    stubs="""\
import pathlib
def slice_file(path: str | pathlib.Path, start: int = 1, end: int | None = None) -> str: ...
""",
    prelude="""\
def slice_file(path: str | pathlib.Path, start: int = 1, end: int | None = None) -> str:
    path_str = str(path)
    try:
        with open(path_str) as f:
            text = f.read()
    except ValueError:
        with open(path_str, "rb") as f:
            text = f.read().decode("utf-8", "replace")
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return "=== " + path_str + " (empty) ==="
    lo = max(1, start)
    hi = total if end is None else min(total, end)
    if lo > total or hi < lo:
        return "=== " + path_str + ":" + str(lo) + "-" + str(hi) + " (of " + str(total) + " lines) ==="
    width = max(4, len(str(hi)))
    header = "=== " + path_str + ":" + str(lo) + "-" + str(hi) + " (of " + str(total) + ") ==="
    body = [str(i).rjust(width) + ": " + lines[i - 1] for i in range(lo, hi + 1)]
    return "\\n".join([header] + body)
""",
)

SLICE_FILE_NOTE = (
    " `print(slice_file(path, start=1, end=None))` (predefined, no `await`) shows numbered lines "
    "(1-based, inclusive) with a header."
)

SHOW_HELPER = SandboxHelper(
    names=frozenset({"show"}),
    stubs="""\
def show(r: dict[str, Any] | list[Any] | tuple[Any, ...], n: int = 40, pattern: str | None = None) -> str: ...
""",
    prelude="""\
import re
from typing import Any


def _grep(text: str, pattern: str) -> str:
    result = []
    remaining = 0
    for number, line in enumerate(text.splitlines(), 1):
        if re.search(pattern, line, re.IGNORECASE):
            if len(result) < 50:
                result.append(str(number) + ": " + line)
            else:
                remaining += 1
    if remaining > 0:
        result.append("[" + str(remaining) + " more matches]")
    return "\\n".join(result)


def _view(text: str, n: int) -> str:
    lines = text.splitlines()
    n = max(0, n)
    if len(lines) <= 2 * n:
        return "\\n".join(lines)
    k = max(1, n // 4) if n > 0 else 0
    omitted = len(lines) - k - n
    marker = (
        "[... " + str(omitted) + " of " + str(len(lines)) + " lines omitted; "
        + "print the stream or use show(r, pattern=...) to see them ...]"
    )
    return "\\n".join(lines[:k] + [marker] + lines[len(lines) - n:])


def _show_one(r: Any, n: int, pattern: str | None) -> str:
    if not isinstance(r, dict):
        return type(r).__name__ + ": " + str(r) if isinstance(r, BaseException) else str(r)
    fields = []
    for key in ["exit_code", "status", "process_id"]:
        value = r.get(key)
        if value is not None:
            fields.append(key + "=" + str(value))
    if r.get("truncated"):
        fields.append("truncated=True")
    result = [" ".join(fields)]
    stderr = r.get("stderr") or ""
    if stderr:
        result.extend(["--- stderr", _grep(stderr, pattern) if pattern is not None else _view(stderr, n)])
    stdout = r.get("stdout") or ""
    result.extend(["--- stdout", _grep(stdout, pattern) if pattern is not None else _view(stdout, n)])
    return "\\n".join(result)


def show(r: dict[str, Any] | list[Any] | tuple[Any, ...], n: int = 40, pattern: str | None = None) -> str:
    if isinstance(r, (list, tuple)):
        parts = []
        for i, item in enumerate(r):
            parts.append("=== [" + str(i) + "] ===\\n" + _show_one(item, n, pattern))
        return "\\n".join(parts)
    if isinstance(r, dict) and r and all([isinstance(v, (dict, BaseException)) for v in r.values()]):
        parts = []
        for label, item in r.items():
            parts.append("=== " + str(label) + " ===\\n" + _show_one(item, n, pattern))
        return "\\n".join(parts)
    return _show_one(r, n, pattern)
""",
)

# The prompt gives the overall print cap; the shell stub lists the result fields.
_PRINT_NOTE = (
    "Print only what you need, not `r` (one escaped line): "
    "`print(r['stderr'][-3000:], r['stdout'][-3000:])` or `print(show(r))`"
)
_HELPERS_NOTE = "Print `show(r)`, not `r` (one escaped line)"
_SHOW_NOTE = (
    " for exit_code, status ('completed', 'failed', 'running', ...), then stderr and stdout "
    "(full up to `2*n` lines each, default `n=40`)."
)
_HELPERS_LIMITS = (
    " Longer streams show the first `n//4` and last `n` lines with omissions marked. "
    "Try `n=200` for more."
)
_SHOW_OPTIONS = (
    " Pass `pattern='error|fail'` for numbered matches or a list/`{label: r}` for batches. "
    "`r['truncated']` flags lost output (limit: 1M characters per stream)."
)


def shell_output_note(
    guidance: PtcOutputGuidance,
    *,
    call: str,
    wait: str | None,
    read: str | None,
) -> str:
    """Render the guidance for ``call``; ``wait`` and ``read`` are process calls, if any."""
    if guidance == "off":
        return ""
    helpers = guidance == "helpers"
    note = f"- Shell: `r = {call}`. " + (_HELPERS_NOTE if helpers else _PRINT_NOTE) + _SHOW_NOTE
    if helpers:
        note += _HELPERS_LIMITS
    note += _SHOW_OPTIONS
    if wait:
        example = f"print(show({wait}))" if helpers else f"r = {wait}"
        note += f" If 'running', `{example}` for new output; recheck status."
    note += ' Save for later: `await store("r", r)`.'
    if read:
        note += f" `{read}` searches kept output, if any."
    return note + "\n"
