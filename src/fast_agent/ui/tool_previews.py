"""Toolkit-neutral diff and argument preview builder for tool calls.

Used by interactive review sheets (``ToolReviewSheet``) and inline transcript diff cards.
This module must remain free of Textual, ``prompt_toolkit``, and ``ui.live`` imports.
"""

from __future__ import annotations

import difflib
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fast_agent.patch.errors import ParseError
from fast_agent.patch.parser import (
    BEGIN_PATCH_MARKER,
    END_PATCH_MARKER,
    AddFileHunk,
    DeleteFileHunk,
    ParseMode,
    UpdateFileHunk,
    parse_patch_text,
)
from fast_agent.ui.apply_patch_preview import extract_apply_patch_text
from fast_agent.utils.tool_names import is_shell_execution_tool_name, normalize_tool_name

DEFAULT_MAX_DIFF_LINES = 200
DEFAULT_MAX_JSON_LINES = 200
DEFAULT_MAX_FILE_BYTES = 256 * 1024

_EDIT_TOOL_NAMES = frozenset({"edit_file", "replace_in_file", "str_replace"})
_WRITE_TOOL_NAMES = frozenset({"write_text_file", "write_file", "create_file", "save_file"})
_PATCH_TOOL_NAMES = frozenset({"apply_patch", "patch_file"})
_READ_TOOL_NAMES = frozenset(
    {"read_text_file", "read_file", "view_file", "slice_file", "cat", "read"}
)
_SEARCH_TOOL_NAMES = frozenset({"grep", "rg", "ripgrep", "find", "glob", "search", "search_files"})


@dataclass(frozen=True, slots=True)
class FileEditHunk:
    """One unified-diff hunk inside a ``FileEditPreview``."""

    header: str
    lines: tuple[str, ...]
    added: int = 0
    removed: int = 0


@dataclass(frozen=True, slots=True)
class FileEditPreview:
    """Structured diff preview for file-mutating tool calls."""

    kind: Literal["edit", "write", "create", "patch"]
    paths: tuple[str, ...]
    added_lines: int
    removed_lines: int
    hunk_count: int
    diff_lines: tuple[str, ...]
    summary: str
    truncated_lines: int = 0
    hunks: tuple[FileEditHunk, ...] = ()
    full_patch: str = ""


@dataclass(frozen=True, slots=True)
class ToolArgsPreview:
    """Toolkit-neutral preview of a tool call's arguments or file diff."""

    tool_name: str
    verb: str
    subject: str
    file_edit: FileEditPreview | None = None
    json_lines: tuple[str, ...] = ()
    shell_command: str | None = None


def _resolve_target_path(path_str: str, cwd: Path | None) -> Path:
    target = Path(path_str)
    if not target.is_absolute() and cwd is not None:
        return cwd / target
    return target


def read_regular_text_file(
    path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> str | None:
    """Safely read a regular UTF-8 text file without blocking on FIFOs or special files."""
    try:
        path_str = os.fspath(path)
    except (TypeError, ValueError):
        return None
    if "\x00" in path_str:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path_str, flags)
    except (OSError, ValueError):
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size > max_bytes:
            return None
        chunks: list[bytes] = []
        total = 0
        while total <= max_bytes:
            chunk = os.read(fd, min(65536, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > max_bytes:
            return None
        raw = b"".join(chunks)
    except OSError:
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


_read_regular_text_file = read_regular_text_file


def _extract_hunks(diff_lines: list[str]) -> tuple[FileEditHunk, ...]:
    hunks: list[FileEditHunk] = []
    cur_header: str | None = None
    cur_lines: list[str] = []
    cur_added = 0
    cur_removed = 0

    def _flush() -> None:
        nonlocal cur_header, cur_lines, cur_added, cur_removed
        if cur_header is not None:
            hunks.append(
                FileEditHunk(
                    header=cur_header,
                    lines=tuple(cur_lines),
                    added=cur_added,
                    removed=cur_removed,
                )
            )
            cur_header = None
            cur_lines = []
            cur_added = 0
            cur_removed = 0

    for line in diff_lines:
        if line.startswith("@@"):
            _flush()
            cur_header = line
            continue
        if cur_header is not None:
            cur_lines.append(line)
            if line.startswith("+") and not line.startswith("+++"):
                cur_added += 1
            elif line.startswith("-") and not line.startswith("---"):
                cur_removed += 1
    _flush()
    return tuple(hunks)


def _cap_lines(lines: list[str], max_lines: int) -> tuple[tuple[str, ...], int]:
    if max_lines <= 0 or len(lines) <= max_lines:
        return tuple(lines), 0
    return tuple(lines[:max_lines]), len(lines) - max_lines


def _format_single_file_summary(added: int, removed: int, hunk_count: int) -> str:
    if added == 0 and removed == 0 and hunk_count == 0:
        return "no changes"
    hunk_word = "hunk" if hunk_count == 1 else "hunks"
    return f"+{added} −{removed} · {hunk_count} {hunk_word}"


def _format_multi_file_summary(file_count: int, added: int, removed: int, hunk_count: int) -> str:
    if file_count <= 1:
        return _format_single_file_summary(added, removed, hunk_count)
    return f"{file_count} files · +{added} −{removed}"


def _unified_diff_body(
    old_lines: list[str],
    new_lines: list[str],
    *,
    path: str,
    context_lines: int = 3,
) -> list[str]:
    raw = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=path,
            tofile=path,
            n=context_lines,
            lineterm="",
        )
    )
    if len(raw) >= 2 and raw[0].startswith("--- ") and raw[1].startswith("+++ "):
        return raw[2:]
    return raw


def _build_edit_preview(
    arguments: Mapping[str, object],
    *,
    cwd: Path | None,
    max_diff_lines: int,
    read_existing_files: bool = True,
) -> FileEditPreview | None:
    path = arguments.get("path") or arguments.get("file_path") or arguments.get("filename")
    old_str = arguments["old_string"] if "old_string" in arguments else arguments.get("old_str")
    new_str = arguments["new_string"] if "new_string" in arguments else arguments.get("new_str")
    replace_all = bool(arguments.get("replace_all", False))

    if (
        not isinstance(path, str)
        or not path.strip()
        or not isinstance(old_str, str)
        or not isinstance(new_str, str)
    ):
        return None

    target = _resolve_target_path(path, cwd)
    existing = read_regular_text_file(target) if read_existing_files else None

    if existing is not None and old_str and old_str in existing:
        updated = (
            existing.replace(old_str, new_str)
            if replace_all
            else existing.replace(old_str, new_str, 1)
        )
        all_diff = _unified_diff_body(existing.splitlines(), updated.splitlines(), path=path)
    else:
        all_diff = _unified_diff_body(old_str.splitlines(), new_str.splitlines(), path=path)

    added = sum(1 for ln in all_diff if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in all_diff if ln.startswith("-") and not ln.startswith("---"))
    hunks = _extract_hunks(all_diff)
    hunk_count = len(hunks)
    full_patch = "\n".join(all_diff)
    capped, truncated = _cap_lines(all_diff, max_diff_lines)
    return FileEditPreview(
        kind="edit",
        paths=(path,),
        added_lines=added,
        removed_lines=removed,
        hunk_count=hunk_count,
        diff_lines=capped,
        summary=_format_single_file_summary(added, removed, hunk_count),
        truncated_lines=truncated,
        hunks=hunks,
        full_patch=full_patch,
    )


def _build_write_preview(
    arguments: Mapping[str, object],
    *,
    cwd: Path | None,
    max_diff_lines: int,
    read_existing_files: bool = True,
) -> FileEditPreview | None:
    path = arguments.get("path") or arguments.get("file_path") or arguments.get("filename")
    content = arguments["content"] if "content" in arguments else arguments.get("text")
    if not isinstance(path, str) or not path.strip() or not isinstance(content, str):
        return None

    target = _resolve_target_path(path, cwd)
    existing = read_regular_text_file(target) if read_existing_files else None
    new_lines = content.splitlines()

    if existing is not None:
        all_diff = _unified_diff_body(existing.splitlines(), new_lines, path=path)
        added = sum(1 for ln in all_diff if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in all_diff if ln.startswith("-") and not ln.startswith("---"))
        hunks = _extract_hunks(all_diff)
        hunk_count = len(hunks)
        full_patch = "\n".join(all_diff)
        capped, truncated = _cap_lines(all_diff, max_diff_lines)
        return FileEditPreview(
            kind="write",
            paths=(path,),
            added_lines=added,
            removed_lines=removed,
            hunk_count=hunk_count,
            diff_lines=capped,
            summary=_format_single_file_summary(added, removed, hunk_count),
            truncated_lines=truncated,
            hunks=hunks,
            full_patch=full_patch,
        )

    added = len(new_lines)
    header = f"@@ -0,0 +1,{added} @@"
    all_diff = [header, *(f"+{ln}" for ln in new_lines)]
    hunks = _extract_hunks(all_diff)
    full_patch = "\n".join(all_diff)
    capped, truncated = _cap_lines(all_diff, max_diff_lines)
    kind: Literal["write", "create"] = "create" if read_existing_files else "write"
    hunk_count = 1 if added > 0 else 0
    summary = (
        f"+{added} new"
        if read_existing_files
        else _format_single_file_summary(added, 0, hunk_count)
    )
    return FileEditPreview(
        kind=kind,
        paths=(path,),
        added_lines=added,
        removed_lines=0,
        hunk_count=hunk_count,
        diff_lines=capped,
        summary=summary,
        truncated_lines=truncated,
        hunks=hunks,
        full_patch=full_patch,
    )


def _extract_embedded_patch_text(command: str) -> str | None:
    extracted = extract_apply_patch_text(command)
    if extracted is not None:
        return extracted
    begin_idx = command.find(BEGIN_PATCH_MARKER)
    if begin_idx < 0:
        return None
    end_idx = command.find(END_PATCH_MARKER, begin_idx)
    if end_idx < 0:
        return None
    patch_text = command[begin_idx : end_idx + len(END_PATCH_MARKER)].strip()
    return patch_text or None


def _chunk_diff_lines(old_lines: list[str], new_lines: list[str]) -> list[str]:
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    out: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ln in old_lines[i1:i2]:
                out.append(f" {ln}")
        elif tag == "delete":
            for ln in old_lines[i1:i2]:
                out.append(f"-{ln}")
        elif tag == "insert":
            for ln in new_lines[j1:j2]:
                out.append(f"+{ln}")
        elif tag == "replace":
            for ln in old_lines[i1:i2]:
                out.append(f"-{ln}")
            for ln in new_lines[j1:j2]:
                out.append(f"+{ln}")
    return out


def _build_patch_preview(
    patch_text: str,
    *,
    cwd: Path | None,
    max_diff_lines: int,
    read_existing_files: bool = True,
) -> FileEditPreview | None:
    if not patch_text.strip():
        return None

    paths: list[str] = []
    seen_paths: set[str] = set()
    all_diff: list[str] = []
    added = 0
    removed = 0
    hunk_count = 0

    def _add_path(p: str) -> None:
        if p and p not in seen_paths:
            seen_paths.add(p)
            paths.append(p)

    try:
        parsed = parse_patch_text(patch_text, ParseMode.LENIENT)
    except ParseError:
        # Fallback: best-effort line scan for malformed or partial patches
        for ln in patch_text.splitlines():
            if ln.startswith(("*** Update File: ", "*** Add File: ", "*** Delete File: ")):
                _add_path(ln.split(": ", 1)[1].strip())
                all_diff.append(ln)
            elif ln.startswith("@@"):
                hunk_count += 1
                all_diff.append(ln)
            elif ln.startswith("+") and not ln.startswith("+++"):
                added += 1
                all_diff.append(ln)
            elif ln.startswith("-") and not ln.startswith("---"):
                removed += 1
                all_diff.append(ln)
            elif ln.startswith(" "):
                all_diff.append(ln)
        if not paths and not all_diff:
            return None
        hunks = _extract_hunks(all_diff)
        full_patch = "\n".join(all_diff)
        capped, truncated = _cap_lines(all_diff, max_diff_lines)
        return FileEditPreview(
            kind="patch",
            paths=tuple(paths),
            added_lines=added,
            removed_lines=removed,
            hunk_count=hunk_count or len(hunks),
            diff_lines=capped,
            summary=_format_multi_file_summary(
                len(paths), added, removed, hunk_count or len(hunks)
            ),
            truncated_lines=truncated,
            hunks=hunks,
            full_patch=full_patch,
        )

    for hunk in parsed.hunks:
        p_str = hunk.path.as_posix()
        _add_path(p_str)
        if isinstance(hunk, AddFileHunk):
            all_diff.append(f"*** Add File: {p_str}")
            content_lines = hunk.contents.splitlines()
            all_diff.append(f"@@ -0,0 +1,{len(content_lines)} @@")
            hunk_count += 1
            for ln in content_lines:
                all_diff.append(f"+{ln}")
                added += 1
        elif isinstance(hunk, DeleteFileHunk):
            all_diff.append(f"*** Delete File: {p_str}")
            existing = (
                read_regular_text_file(_resolve_target_path(p_str, cwd))
                if read_existing_files
                else None
            )
            if existing is not None:
                old_lines = existing.splitlines()
                all_diff.append(f"@@ -1,{len(old_lines)} +0,0 @@")
                hunk_count += 1
                for ln in old_lines:
                    all_diff.append(f"-{ln}")
                    removed += 1
            else:
                all_diff.append("@@ delete file @@")
                hunk_count += 1
        elif isinstance(hunk, UpdateFileHunk):
            all_diff.append(f"*** Update File: {p_str}")
            if hunk.move_path is not None:
                move_str = hunk.move_path.as_posix()
                _add_path(move_str)
                all_diff.append(f"*** Move to: {move_str}")
            for chunk in hunk.chunks:
                header = f"@@ {chunk.change_context} @@" if chunk.change_context else "@@"
                all_diff.append(header)
                hunk_count += 1
                chunk_lines = _chunk_diff_lines(chunk.old_lines, chunk.new_lines)
                for ln in chunk_lines:
                    all_diff.append(ln)
                    if ln.startswith("+"):
                        added += 1
                    elif ln.startswith("-"):
                        removed += 1

    hunks = _extract_hunks(all_diff)
    full_patch = "\n".join(all_diff)
    capped, truncated = _cap_lines(all_diff, max_diff_lines)
    return FileEditPreview(
        kind="patch",
        paths=tuple(paths),
        added_lines=added,
        removed_lines=removed,
        hunk_count=hunk_count,
        diff_lines=capped,
        summary=_format_multi_file_summary(len(paths), added, removed, hunk_count),
        truncated_lines=truncated,
        hunks=hunks,
        full_patch=full_patch,
    )


def _infer_verb_and_subject(
    tool_name: str,
    arguments: Mapping[str, object],
) -> tuple[str, str]:
    base = normalize_tool_name(tool_name) or tool_name.lower()

    if is_shell_execution_tool_name(tool_name):
        cmd = str(arguments.get("command") or arguments.get("cmd") or "").strip()
        first_line = cmd.splitlines()[0].strip() if cmd else tool_name
        return "run", first_line[:96]

    if base in _READ_TOOL_NAMES:
        path = str(
            arguments.get("path") or arguments.get("file_path") or arguments.get("filename") or ""
        )
        return "read", path or tool_name

    if base in _EDIT_TOOL_NAMES or base in _PATCH_TOOL_NAMES:
        path = str(
            arguments.get("path") or arguments.get("file_path") or arguments.get("filename") or ""
        )
        return "edit", path or tool_name

    if base in _WRITE_TOOL_NAMES:
        path = str(
            arguments.get("path") or arguments.get("file_path") or arguments.get("filename") or ""
        )
        return "write", path or tool_name

    if base in _SEARCH_TOOL_NAMES or "search" in base:
        query = str(
            arguments.get("query")
            or arguments.get("pattern")
            or arguments.get("q")
            or arguments.get("text")
            or ""
        )
        return "search", query[:80] if query else tool_name

    if "fetch" in base or base.startswith(("http", "web_", "get_url")):
        url = str(arguments.get("url") or arguments.get("uri") or "")
        return "fetch", url[:96] if url else tool_name

    for key in ("path", "file_path", "url", "command", "query", "name", "id", "session_id", "repo"):
        val = arguments.get(key)
        if val is not None and str(val).strip():
            text = str(val).strip().splitlines()[0]
            return "call", text[:80]

    return "call", tool_name


def _format_json_lines(
    arguments: Mapping[str, object],
    *,
    max_lines: int = DEFAULT_MAX_JSON_LINES,
) -> tuple[str, ...]:
    try:
        rendered = json.dumps(dict(arguments), ensure_ascii=False, indent=2, default=str)
    except Exception:
        rendered = repr(dict(arguments))
    lines = rendered.splitlines()
    if max_lines > 0 and len(lines) > max_lines:
        omitted = len(lines) - max_lines
        return (*lines[:max_lines], f"... ({omitted} more lines)")
    return tuple(lines)


_LOCAL_PREVIEW_SERVERS: frozenset[str | None] = frozenset({None, "", "local", "acp_terminal"})


def build_tool_args_preview(
    tool_name: str,
    arguments: Mapping[str, object] | None,
    *,
    server_name: str | None = None,
    cwd: Path | None = None,
    max_diff_lines: int = DEFAULT_MAX_DIFF_LINES,
    read_existing_files: bool = True,
) -> ToolArgsPreview:
    """Build a toolkit-neutral diff or JSON preview for a tool call."""
    args: Mapping[str, object] = arguments if isinstance(arguments, Mapping) else {}
    base = normalize_tool_name(tool_name) or tool_name.lower()
    is_local = server_name in _LOCAL_PREVIEW_SERVERS

    file_edit: FileEditPreview | None = None
    shell_command: str | None = None
    verb, subject = _infer_verb_and_subject(tool_name, args)

    if is_local and base in _EDIT_TOOL_NAMES:
        file_edit = _build_edit_preview(
            args,
            cwd=cwd,
            max_diff_lines=max_diff_lines,
            read_existing_files=read_existing_files,
        )
        if file_edit is not None:
            verb = "edit"
            subject = file_edit.paths[0]
    elif is_local and base in _WRITE_TOOL_NAMES:
        file_edit = _build_write_preview(
            args,
            cwd=cwd,
            max_diff_lines=max_diff_lines,
            read_existing_files=read_existing_files,
        )
        if file_edit is not None:
            verb = "write"
            subject = file_edit.paths[0]
    elif is_local and base in _PATCH_TOOL_NAMES:
        patch_raw = args.get("patch") or args.get("input") or args.get("text") or args.get("diff")
        if not isinstance(patch_raw, str):
            for val in args.values():
                if isinstance(val, str) and BEGIN_PATCH_MARKER in val:
                    patch_raw = val
                    break
        if isinstance(patch_raw, str):
            file_edit = _build_patch_preview(
                patch_raw,
                cwd=cwd,
                max_diff_lines=max_diff_lines,
                read_existing_files=read_existing_files,
            )
            if file_edit is not None:
                verb = "edit"
                if len(file_edit.paths) == 1:
                    subject = file_edit.paths[0]
                elif len(file_edit.paths) > 1:
                    subject = f"{len(file_edit.paths)} files"
    elif is_local and is_shell_execution_tool_name(tool_name):
        cmd = args.get("command") or args.get("cmd")
        if isinstance(cmd, str):
            embedded = _extract_embedded_patch_text(cmd)
            if embedded is not None:
                shell_command = cmd
                file_edit = _build_patch_preview(
                    embedded,
                    cwd=cwd,
                    max_diff_lines=max_diff_lines,
                    read_existing_files=read_existing_files,
                )

    json_lines = (
        ()
        if (file_edit is not None and shell_command is None)
        else _format_json_lines(args, max_lines=max_diff_lines)
    )
    return ToolArgsPreview(
        tool_name=tool_name,
        verb=verb,
        subject=subject,
        file_edit=file_edit,
        json_lines=json_lines,
        shell_command=shell_command,
    )


__all__ = [
    "DEFAULT_MAX_DIFF_LINES",
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_MAX_JSON_LINES",
    "FileEditHunk",
    "FileEditPreview",
    "ToolArgsPreview",
    "build_tool_args_preview",
    "read_regular_text_file",
]
