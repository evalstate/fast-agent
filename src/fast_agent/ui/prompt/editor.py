"""External editor integration helpers (toolkit-neutral v2)."""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.console import rich_print
from fast_agent.utils.commandline import split_commandline

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class EditorOutcome:
    """Structured result from launching an external ``$VISUAL`` / ``$EDITOR``."""

    text: str
    cursor: int
    changed: bool
    aborted: bool = False
    cleared: bool = False
    error: str | None = None
    editor_label: str = ""


def _print_styled(message: str, style: str) -> None:
    rich_print(Text(message, style=style))


def offset_to_line_col(text: str, cursor: int) -> tuple[int, int]:
    """Convert a 0-based character offset in ``text`` to 1-based ``(line, col)``."""
    clamped = max(0, min(len(text), cursor))
    prefix = text[:clamped]
    line = prefix.count("\n") + 1
    last_nl = prefix.rfind("\n")
    col = (clamped - last_nl) if last_nl != -1 else (clamped + 1)
    return line, col


def offset_to_line_byte_col(text: str, cursor: int) -> tuple[int, int]:
    """Convert a 0-based character offset in ``text`` to 1-based ``(line, utf8_byte_col)``."""
    clamped = max(0, min(len(text), cursor))
    prefix = text[:clamped]
    line = prefix.count("\n") + 1
    last_nl = prefix.rfind("\n")
    line_prefix = prefix[last_nl + 1 :] if last_nl != -1 else prefix
    byte_col = len(line_prefix.encode("utf-8")) + 1
    return line, byte_col


def build_editor_argv(
    editor_cmd: Sequence[str],
    file_path: str,
    *,
    line: int = 1,
    col: int = 1,
    byte_col: int | None = None,
) -> list[str]:
    """Build editor argv that opens ``file_path`` at 1-based ``(line, col)`` (byte_col for Vim)."""
    cmd = list(editor_cmd)
    if not cmd:
        return [file_path]

    safe_line = max(1, line)
    safe_col = max(1, col)
    safe_byte_col = max(1, byte_col if byte_col is not None else col)
    exe = Path(cmd[0]).stem.lower()

    if exe in {"vim", "nvim", "vi"}:
        return [*cmd, f"+call cursor({safe_line},{safe_byte_col})", file_path]

    if exe in {"hx", "helix", "micro"}:
        return [*cmd, f"{file_path}:{safe_line}:{safe_col}"]

    if exe == "nano":
        return [*cmd, f"+{safe_line},{safe_col}", file_path]

    if exe in {"kak", "emacs", "emacsclient"}:
        return [*cmd, f"+{safe_line}:{safe_col}", file_path]

    if exe in {"code", "code-insiders", "cursor", "windsurf", "codium"}:
        args = list(cmd)
        if "--wait" not in args[1:] and "-w" not in args[1:]:
            args.append("--wait")
        args.extend(["--goto", f"{file_path}:{safe_line}:{safe_col}"])
        return args

    if exe in {"zed", "zeditor", "subl", "sublime_text"}:
        args = list(cmd)
        if "--wait" not in args[1:] and "-w" not in args[1:]:
            args.append("--wait")
        args.append(f"{file_path}:{safe_line}:{safe_col}")
        return args

    return [*cmd, file_path]


def _resolve_editor_command(
    env: Mapping[str, str] | None = None,
) -> tuple[list[str] | None, str | None, str]:
    source_env = os.environ if env is None else env
    editor_cmd_str = source_env.get("VISUAL") or source_env.get("EDITOR")
    if not editor_cmd_str:
        editor_cmd_str = "notepad" if os.name == "nt" else "nano"

    try:
        editor_cmd_list = split_commandline(editor_cmd_str, syntax="posix")
        if not editor_cmd_list:
            raise ValueError("Editor command string is empty or invalid.")
    except ValueError as exc:
        return (
            None,
            f"Error: Invalid editor command string ('{editor_cmd_str}'): {exc}",
            editor_cmd_str,
        )

    label = Path(editor_cmd_list[0]).name or editor_cmd_list[0]
    return editor_cmd_list, None, label


def _create_editor_temp_file(initial_text: str) -> tuple[str | None, str | None]:
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+",
            delete=False,
            prefix="fast-agent-draft-",
            suffix=".md",
            encoding="utf-8",
        ) as tmp_file:
            if initial_text:
                tmp_file.write(initial_text)
                tmp_file.flush()
            return tmp_file.name, None
    except Exception as exc:
        return None, f"Error: Could not create temporary file for editor: {exc}"


def _remove_editor_temp_file(temp_file_path: str | None) -> None:
    if temp_file_path is None:
        return
    temp_file = Path(temp_file_path)
    if not temp_file.exists():
        return
    try:
        temp_file.unlink()
    except OSError:
        pass


def _normalize_editor_output(raw_text: str, initial_text: str) -> str:
    """Strip a single trailing newline added by POSIX editors without touching indentation."""
    if not initial_text.endswith(("\n", "\r")):
        if raw_text.endswith("\r\n"):
            return raw_text[:-2]
        if raw_text.endswith("\n"):
            return raw_text[:-1]
    return raw_text


def _smart_post_edit_cursor(initial_text: str, edited_text: str, prev_cursor: int) -> int:
    """Place cursor at the end of the modified region, or keep it if unchanged."""
    if edited_text == initial_text:
        return prev_cursor

    max_prefix = min(len(initial_text), len(edited_text))
    prefix = 0
    while prefix < max_prefix and initial_text[prefix] == edited_text[prefix]:
        prefix += 1

    max_suffix = min(len(initial_text) - prefix, len(edited_text) - prefix)
    suffix = 0
    while (
        suffix < max_suffix
        and initial_text[len(initial_text) - 1 - suffix]
        == edited_text[len(edited_text) - 1 - suffix]
    ):
        suffix += 1

    return len(edited_text) - suffix


@dataclass(frozen=True, slots=True)
class _PreparedEditorLaunch:
    clamped_cursor: int
    editor_bin: str
    editor_label: str
    temp_file_path: str
    argv: list[str]


def _aborted_editor_outcome(
    initial_text: str,
    clamped_cursor: int,
    *,
    editor_label: str,
    error: str | None = None,
) -> EditorOutcome:
    return EditorOutcome(
        text=initial_text,
        cursor=clamped_cursor,
        changed=False,
        aborted=True,
        error=error,
        editor_label=editor_label,
    )


def _prepare_editor_launch(
    initial_text: str,
    *,
    cursor: int | None,
    env: Mapping[str, str] | None,
) -> _PreparedEditorLaunch | EditorOutcome:
    clamped_cursor = len(initial_text) if cursor is None else max(0, min(len(initial_text), cursor))

    editor_cmd, cmd_error, editor_label = _resolve_editor_command(env)
    if editor_cmd is None:
        return _aborted_editor_outcome(
            initial_text,
            clamped_cursor,
            editor_label=editor_label,
            error=cmd_error,
        )

    temp_file_path, tmp_error = _create_editor_temp_file(initial_text)
    if temp_file_path is None:
        return _aborted_editor_outcome(
            initial_text,
            clamped_cursor,
            editor_label=editor_label,
            error=tmp_error,
        )

    line, col = offset_to_line_col(initial_text, clamped_cursor)
    _, byte_col = offset_to_line_byte_col(initial_text, clamped_cursor)
    argv = build_editor_argv(editor_cmd, temp_file_path, line=line, col=col, byte_col=byte_col)
    return _PreparedEditorLaunch(
        clamped_cursor=clamped_cursor,
        editor_bin=editor_cmd[0],
        editor_label=editor_label,
        temp_file_path=temp_file_path,
        argv=argv,
    )


def _extract_editor_error_outcome(
    exc: Exception,
    *,
    initial_text: str,
    launch: _PreparedEditorLaunch,
) -> EditorOutcome:
    if isinstance(exc, FileNotFoundError):
        error_msg = (
            f"Error: Editor command '{launch.editor_bin}' not found. "
            f"Please set $VISUAL or $EDITOR correctly, or install '{launch.editor_bin}'."
        )
    elif isinstance(exc, OSError):
        error_msg = f"Error: Could not launch editor '{launch.editor_bin}': {exc}"
    else:
        error_msg = f"An unexpected error occurred while launching or using the editor: {exc}"
    return _aborted_editor_outcome(
        initial_text,
        launch.clamped_cursor,
        editor_label=launch.editor_label,
        error=error_msg,
    )


def _finalize_editor_outcome(
    initial_text: str,
    raw_edited: str,
    launch: _PreparedEditorLaunch,
) -> EditorOutcome:
    edited = _normalize_editor_output(raw_edited, initial_text)
    changed = edited != initial_text
    cleared = bool(initial_text.strip() and not edited.strip())
    next_cursor = _smart_post_edit_cursor(initial_text, edited, launch.clamped_cursor)
    return EditorOutcome(
        text=edited,
        cursor=next_cursor,
        changed=changed,
        aborted=False,
        cleared=cleared,
        error=None,
        editor_label=launch.editor_label,
    )


def edit_text_in_editor(
    initial_text: str = "",
    *,
    cursor: int | None = None,
    env: Mapping[str, str] | None = None,
) -> EditorOutcome:
    """Open ``$VISUAL`` / ``$EDITOR`` on a ``.md`` temp file and return a structured outcome.

    Never prints to stdout/stderr so raw-TTY stream sessions and alt-screen apps
    can render errors calmly in their own status/toast surface.
    """
    prepared = _prepare_editor_launch(initial_text, cursor=cursor, env=env)
    if isinstance(prepared, EditorOutcome):
        return prepared

    proc: subprocess.Popen[bytes] | None = None
    try:
        proc_env = None if env is None else dict(env)
        proc = subprocess.Popen(prepared.argv, env=proc_env)
        if proc.wait() != 0:
            return _aborted_editor_outcome(
                initial_text,
                prepared.clamped_cursor,
                editor_label=prepared.editor_label,
            )
        raw_edited = Path(prepared.temp_file_path).read_text(encoding="utf-8")
    except Exception as exc:
        return _extract_editor_error_outcome(exc, initial_text=initial_text, launch=prepared)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        _remove_editor_temp_file(prepared.temp_file_path)

    return _finalize_editor_outcome(initial_text, raw_edited, prepared)


async def _terminate_async_process(proc: asyncio.subprocess.Process) -> None:
    """Terminate and reap an external editor subprocess before returning control to the TUI."""
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    except Exception:
        pass
    try:
        await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=0.5)
    except (TimeoutError, asyncio.CancelledError, Exception):
        pass
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        except Exception:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=1.0)
        except (TimeoutError, asyncio.CancelledError, Exception):
            pass


async def edit_in_external_editor_async(
    initial_text: str = "",
    *,
    cursor: int | None = None,
    env: Mapping[str, str] | None = None,
) -> EditorOutcome:
    """Async cancellation-safe ``$VISUAL`` / ``$EDITOR`` launcher.

    If the awaiting task is cancelled while the editor is open, the editor subprocess
    is terminated (and killed if needed) and reaped BEFORE ``CancelledError`` escapes,
    so a suspended TUI never resumes raw mode while the editor still owns stdin.
    """
    prepared = _prepare_editor_launch(initial_text, cursor=cursor, env=env)
    if isinstance(prepared, EditorOutcome):
        return prepared

    proc: asyncio.subprocess.Process | None = None
    try:
        proc_env = None if env is None else dict(env)
        proc = await asyncio.create_subprocess_exec(*prepared.argv, env=proc_env)
        if await proc.wait() != 0:
            return _aborted_editor_outcome(
                initial_text,
                prepared.clamped_cursor,
                editor_label=prepared.editor_label,
            )
        raw_edited = Path(prepared.temp_file_path).read_text(encoding="utf-8")
    except Exception as exc:
        return _extract_editor_error_outcome(exc, initial_text=initial_text, launch=prepared)
    finally:
        if proc is not None and proc.returncode is None:
            await _terminate_async_process(proc)
        _remove_editor_temp_file(prepared.temp_file_path)

    return _finalize_editor_outcome(initial_text, raw_edited, prepared)


def get_text_from_editor(initial_text: str = "") -> str:
    """Open the configured external editor and return edited text (legacy wrapper).

    Falls back to ``nano`` (Unix) or ``notepad`` (Windows) if neither ``$VISUAL``
    nor ``$EDITOR`` is set. Returns ``initial_text`` if an error occurs.
    """
    outcome = edit_text_in_editor(initial_text)
    if outcome.error:
        _print_styled(outcome.error, "red")
    return outcome.text


__all__ = [
    "EditorOutcome",
    "build_editor_argv",
    "edit_in_external_editor_async",
    "edit_text_in_editor",
    "get_text_from_editor",
    "offset_to_line_byte_col",
    "offset_to_line_col",
]
