"""Compact help for canonical sandbox built-ins. Direct tools keep their original docs."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from fast_agent.constants import MIN_PROCESS_POLL_WAIT_SECONDS
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.filesystem_tool_definitions import (
    ATTACH_MEDIA_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)
from fast_agent.utils.tool_names import PROCESS_TOOL_NAME

if TYPE_CHECKING:
    from mcp_types import Tool

    from fast_agent.ptc.stubs import PtcFunction


# Runtime facts travel with the tool snapshot, not the host OS or the direct tool's prose.
SHELL_NAME_META = "fast-agent/shellName"
MEDIA_FORMATS_META = "fast-agent/mediaFormats"


def shell_dialect(name: str) -> str:
    return name.casefold().removesuffix(".exe")


def _document(function: PtcFunction, summary: str, **args: str) -> PtcFunction:
    """Keep the original binding and type information; only replace model-facing prose."""
    return replace(
        function,
        description=summary,
        parameters=tuple(
            replace(p, description=args.get(p.schema_name, p.description))
            for p in function.parameters
        ),
    )


def _shell_docs(function: PtcFunction, tool: Tool, shell_name: str) -> PtcFunction:
    timeout = tool.input_schema["properties"]["timeout"]
    dialect = shell_dialect(shell_name)
    if dialect in {"pwsh", "powershell"}:
        command = "PowerShell code. Do not detach with Start-Process, Start-Job or trailing &."
    elif dialect == "cmd":
        command = "Command text. Do not detach with start."
    else:
        command = "Shell text. Do not detach with &, nohup or disown."
    # The summary covers the return fields. Don't repeat the entire output schema.
    return _document(
        replace(function, returns_shape=None),
        f"Run one command in {shell_name}. Foreground jobs auto-wait; if still running, use "
        "the wait action of `process` before session exit or the job is terminated. "
        "Returns stdout, stderr, exit_code (None while running, timed out or stopped), "
        "status, process_id and truncated.",
        command=command,
        working_directory="Override cwd for this command only.",
        background=(
            "Use background=True for servers or services that must survive session exit, "
            "not slow builds or tests. Omit timeout. Use the stop action of `process` when done."
        ),
        timeout=(
            f"Hard deadline: {timeout['minimum']}–{timeout['maximum']} seconds. "
            "Suppresses normal auto-yield and kills the process group on expiry. "
            "For longer work, omit timeout and wait in the foreground. "
            "Inspect partial results before retrying."
        ),
        check="True waits and raises on failure, timeout or stop. Otherwise check exit_code.",
    )


def _process_docs(function: PtcFunction, tool: Tool) -> PtcFunction:
    props = tool.input_schema["properties"]
    default_wait = props["wait_sec"]["default"]
    return _document(
        function,
        "Manage processes returned by shell. status/wait return shell results with new output; "
        "list returns jobs; stop kills the group; read_output reads retained output, not files. "
        "It returns a dict with combined text in `content`.",
        process_id="Omit for list; required otherwise.",
        action="Defaults to status (immediate), or wait if wait_sec is given.",
        wait_sec=(
            f"0–{props['wait_sec']['maximum']} seconds (default {default_wait}, "
            f"minimum effective {MIN_PROCESS_POLL_WAIT_SECONDS}). Repeat waits sequentially."
        ),
        offset="Byte offset for read_output.",
        limit=f"Preview bytes only (max {props['limit']['maximum']}); does not limit execution.",
        query="Case-sensitive literal filter for read_output.",
    )


def compact_builtin_docs(function: PtcFunction, tool: Tool) -> PtcFunction:
    """Called only for local runtime tools in the canonical sandbox vocabulary."""
    meta = tool.meta or {}
    if SHELL_NAME_META in meta:
        return _shell_docs(function, tool, meta[SHELL_NAME_META])
    if tool.name == PROCESS_TOOL_NAME and "default" in tool.input_schema["properties"]["wait_sec"]:
        return _process_docs(function, tool)

    if tool.name == WRITE_TEXT_FILE_TOOL_NAME:
        return _document(
            function,
            "Create or overwrite a text file.",
            path="Absolute file path.",
            content="Entire new file contents.",
        )
    if tool.name == EDIT_FILE_TOOL_NAME:
        return _document(
            function,
            "Create a file or replace exact text. Returns changed lines and count, "
            "or an error with match locations.",
            path="Absolute or relative file path.",
            new_string="Full contents on create; replacement on edit. Empty deletes matched text.",
            old_string=(
                "Exact, unique text to replace. Omit or pass empty to create only; "
                "fails if the file exists."
            ),
            replace_all="Replace all non-overlapping matches. Default: require one match.",
        )
    if tool.name == ATTACH_MEDIA_TOOL_NAME and MEDIA_FORMATS_META in meta:
        return _document(
            function,
            "`await attach_media(source=...)` automatically stages media for the next turn. "
            "Returns a receipt, not a media handle; no need to print or return it. "
            f"{meta[MEDIA_FORMATS_META]}",
            source=(
                "Path, file:// URI or fetchable URL. Not internal:// or MCP resources. "
                "Use `open()` for plain text/code files."
            ),
            mime_type="Override the inferred type.",
            name="Display name for links.",
            description="Context label for links; usually ignored for embedded files.",
        )
    return function
