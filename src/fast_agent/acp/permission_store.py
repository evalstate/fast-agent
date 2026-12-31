"""
ACP Tool Permission Store

Provides persistent storage for tool execution permissions.
Stores permissions in a human-readable markdown file within the fast-agent home.
"""

import asyncio
import os
import stat
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TextIO
from weakref import WeakValueDictionary

from fast_agent.config import get_settings
from fast_agent.constants import DEFAULT_HOME_DIR
from fast_agent.core.logging.logger import get_logger
from fast_agent.paths import resolve_home_paths
from fast_agent.utils.async_utils import run_in_thread
from fast_agent.utils.markdown import escape_markdown_table_cell

logger = get_logger(__name__)


@dataclass
class _PermissionFileState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    generation: int = 0


# Coordinate live sessions using the same home, without retaining closed workspaces.
_file_states: WeakValueDictionary[Path, _PermissionFileState] = WeakValueDictionary()


def _file_state(path: Path) -> _PermissionFileState:
    # The path already has an absolute home. Never follow a workspace link
    # when choosing the lock and generation used for revocation.
    return _file_states.setdefault(path, _PermissionFileState())


@contextmanager
def _permission_entry(path: Path, *, create: bool = False) -> Generator[tuple[str, int | None]]:
    """Pin the home directory where supported: O_NOFOLLOW alone only guards the leaf."""
    parent = path.parent
    if parent.is_symlink() or parent.is_junction():
        raise OSError(f"Refusing to access permissions directory via symlink: {parent}")
    if create:
        parent.mkdir(parents=True, exist_ok=True)
    directory = None
    if os.open in os.supports_dir_fd:
        directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        name = path.name if directory is not None else str(path)
        try:
            info = os.lstat(name, dir_fd=directory)
        except FileNotFoundError:
            if not create:
                raise
        else:
            if stat.S_ISLNK(info.st_mode):
                raise OSError(f"Refusing to access permissions file via symlink: {path}")
            _check_permissions_file(info)
        yield name, directory
    finally:
        if directory is not None:
            os.close(directory)


def _check_permissions_file(info: os.stat_result) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise OSError("Expected a regular permissions file with a single link")


@contextmanager
def _permissions_file(path: Path, *, write: bool = False) -> Generator[TextIO]:
    flags = (os.O_WRONLY | os.O_CREAT) if write else os.O_RDONLY
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with _permission_entry(path, create=write) as (name, directory):
        fd = os.open(name, flags, 0o600, dir_fd=directory)
    with os.fdopen(fd, "w" if write else "r", encoding="utf-8") as stream:
        # Do not truncate until we have checked the file we actually opened.
        _check_permissions_file(os.fstat(fd))
        if write:
            stream.truncate(0)
        yield stream


def read_permissions_text(path: Path) -> str:
    with _permissions_file(path) as stream:
        return stream.read()


def _write_permissions_text(path: Path, content: str) -> None:
    with _permissions_file(path, write=True) as stream:
        stream.write(content)


def _unlink_permissions_file(path: Path) -> bool:
    try:
        with _permission_entry(path) as (name, directory):
            os.unlink(name, dir_fd=directory)
    except FileNotFoundError:
        return False
    return True


async def reset_permissions(path: Path) -> bool:
    """Serialize reset with saves so a pending write cannot restore revoked entries."""
    state = _file_state(path)
    async with state.lock:
        removed = await run_in_thread(_unlink_permissions_file, path)
        # Even with no file, live caches may hold decisions (manual delete, failed save).
        state.generation += 1
        return removed


def resolve_permissions_path(cwd: str | Path | None = None) -> Path:
    """The auths.md shared by the store and /status. A default home follows the session cwd."""
    settings = get_settings()
    project_local = settings.home is None and settings._fast_agent_home_source == "default"
    base = Path(cwd) if cwd else Path.cwd()
    if project_local:
        # Keep the project-local `.fast-agent` segment unresolved so symlink checks
        # can detect a workspace-supplied `.fast-agent` symlink before touching disk.
        return base.resolve() / DEFAULT_HOME_DIR / "auths.md"
    return resolve_home_paths(settings, cwd=base).permissions_file


class PermissionDecision(str, Enum):
    """Stored permission decisions (only 'always' variants are persisted)."""

    ALLOW_ALWAYS = "allow_always"
    REJECT_ALWAYS = "reject_always"


@dataclass
class PermissionResult:
    """Result of a permission check or request."""

    allowed: bool
    remember: bool = False
    is_cancelled: bool = False

    @classmethod
    def allow_once(cls) -> "PermissionResult":
        """Create an allow-once result (not persisted)."""
        return cls(allowed=True, remember=False)

    @classmethod
    def allow_always(cls) -> "PermissionResult":
        """Create an allow-always result (persisted)."""
        return cls(allowed=True, remember=True)

    @classmethod
    def reject_once(cls) -> "PermissionResult":
        """Create a reject-once result (not persisted)."""
        return cls(allowed=False, remember=False)

    @classmethod
    def reject_always(cls) -> "PermissionResult":
        """Create a reject-always result (persisted)."""
        return cls(allowed=False, remember=True)

    @classmethod
    def cancelled(cls) -> "PermissionResult":
        """Create a cancelled result (rejected, not persisted)."""
        return cls(allowed=False, remember=False, is_cancelled=True)


@dataclass(frozen=True, slots=True)
class PermissionEntry:
    """Stored permission identity for one MCP server/tool pair."""

    server_name: str
    tool_name: str

    @property
    def display_key(self) -> str:
        return f"{self.server_name}/{self.tool_name}"


def _unescape_markdown_table_cell(value: str) -> str:
    result: list[str] = []
    escaped = False
    for char in value:
        if escaped:
            result.append(char)
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        result.append(char)
    if escaped:
        result.append("\\")
    return "".join(result)


def _split_markdown_table_row(line: str) -> list[str]:
    cells: list[str] = []
    current: list[str] = []
    escaped = False
    for char in line.strip()[1:-1]:
        if escaped:
            current.append("\\")
            current.append(char)
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == "|":
            cells.append(_unescape_markdown_table_cell("".join(current).strip()))
            current = []
            continue
        current.append(char)
    if escaped:
        current.append("\\")
    cells.append(_unescape_markdown_table_cell("".join(current).strip()))
    return cells


class PermissionStore:
    """
    Persistent storage for tool execution permissions.

    Stores allow_always and reject_always decisions in a markdown file
    that is human-readable and editable. The file is only created when
    the first 'always' permission is set.

    Thread-safe for concurrent access using asyncio locks.
    """

    def __init__(self, cwd: str | Path | None = None) -> None:
        """
        Initialize the permission store.

        Args:
            cwd: Working directory for the session. If None, uses current directory.
        """
        self._file_path = resolve_permissions_path(cwd)
        self._cache: dict[PermissionEntry, PermissionDecision] = {}
        self._loaded_generation: int | None = None
        self._state = _file_state(self._file_path)

    @property
    def generation(self) -> int:
        return self._state.generation

    @property
    def file_path(self) -> Path:
        """Get the path to the permissions file."""
        return self._file_path

    def _get_permission_key(self, server_name: str, tool_name: str) -> PermissionEntry:
        """Get a unique key for a server/tool combination."""
        return PermissionEntry(server_name, tool_name)

    async def _ensure_loaded(self) -> None:
        """Ensure permissions are loaded from disk (lazy loading)."""
        if self._loaded_generation == self.generation:
            return

        self._cache.clear()
        try:
            await self._load_from_file()
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning(
                f"Failed to load permissions file: {e}",
                name="permission_store_load_error",
            )
        self._loaded_generation = self.generation

    async def _load_from_file(self) -> None:
        """Load permissions from the markdown file."""
        content = await run_in_thread(read_permissions_text, self._file_path)

        # Parse markdown table format:
        # | Server | Tool | Permission |
        # |--------|------|------------|
        # | server1 | tool1 | allow_always |

        in_table = False
        for line_number, line in enumerate(content.splitlines(), start=1):
            stripped_line = line.strip()

            # Skip empty lines and header
            if not stripped_line:
                continue
            if stripped_line.startswith("# "):
                continue
            if stripped_line.startswith(("|--", "| --")):
                in_table = True
                continue
            if stripped_line.startswith("| Server"):
                continue

            # Parse table rows
            if in_table and stripped_line.startswith("|") and stripped_line.endswith("|"):
                parts = _split_markdown_table_row(stripped_line)
                if len(parts) >= 3:
                    server_name, tool_name, permission = parts[0], parts[1], parts[2]
                    if not server_name or not tool_name:
                        continue
                    key = self._get_permission_key(server_name, tool_name)
                    try:
                        self._cache[key] = PermissionDecision(permission)
                    except ValueError:
                        logger.warning(
                            f"Invalid permission value in auths.md: {permission}",
                            name="permission_store_parse_error",
                            file_path=str(self._file_path),
                            line_number=line_number,
                            server_name=server_name,
                            tool_name=tool_name,
                        )

    def _mark_saved(self) -> None:
        self._state.generation += 1
        self._loaded_generation = self.generation

    async def _delete_file(self) -> None:
        await run_in_thread(_unlink_permissions_file, self._file_path)
        self._mark_saved()

    async def _save_to_file(self) -> None:
        """Save permissions to the markdown file."""
        if not self._cache:
            await self._delete_file()
            return

        # Build markdown content
        lines = [
            "# fast-agent Tool Permissions",
            "",
            "This file stores persistent tool execution permissions.",
            "You can edit this file manually to add or remove permissions.",
            "",
            "| Server | Tool | Permission |",
            "|--------|------|------------|",
        ]

        for key, decision in sorted(self._cache.items(), key=lambda item: item[0].display_key):
            server_name = escape_markdown_table_cell(key.server_name)
            tool_name = escape_markdown_table_cell(key.tool_name)
            lines.append(f"| {server_name} | {tool_name} | {decision.value} |")

        lines.append("")  # Trailing newline
        content = "\n".join(lines)

        await run_in_thread(_write_permissions_text, self._file_path, content)
        self._mark_saved()

        logger.debug(
            f"Saved {len(self._cache)} permissions to {self._file_path}",
            name="permission_store_saved",
        )

    async def get(self, server_name: str, tool_name: str) -> PermissionDecision | None:
        """
        Get stored permission for a server/tool.

        Args:
            server_name: Name of the MCP server
            tool_name: Name of the tool

        Returns:
            PermissionDecision if stored, None if not found
        """
        async with self._state.lock:
            await self._ensure_loaded()
            key = self._get_permission_key(server_name, tool_name)
            return self._cache.get(key)

    async def set(self, server_name: str, tool_name: str, decision: PermissionDecision) -> None:
        """
        Store a permission decision.

        Args:
            server_name: Name of the MCP server
            tool_name: Name of the tool
            decision: The permission decision to store
        """
        async with self._state.lock:
            await self._ensure_loaded()
            key = self._get_permission_key(server_name, tool_name)
            self._cache[key] = decision
            try:
                await self._save_to_file()
            except Exception as e:
                logger.warning(
                    f"Failed to save permissions file: {e}",
                    name="permission_store_save_error",
                )
                # Continue - in-memory cache is still valid

    async def remove(self, server_name: str, tool_name: str) -> bool:
        """
        Remove a stored permission.

        Args:
            server_name: Name of the MCP server
            tool_name: Name of the tool

        Returns:
            True if permission was removed, False if not found
        """
        async with self._state.lock:
            await self._ensure_loaded()
            key = self._get_permission_key(server_name, tool_name)
            if key in self._cache:
                del self._cache[key]
                try:
                    await self._save_to_file()
                except Exception as e:
                    logger.warning(
                        f"Failed to save permissions file after removal: {e}",
                        name="permission_store_save_error",
                    )
                return True
            return False

    async def clear(self) -> None:
        """Clear all stored permissions."""
        async with self._state.lock:
            self._cache.clear()
            try:
                await self._delete_file()
            except Exception as e:
                logger.warning(
                    f"Failed to delete permissions file: {e}",
                    name="permission_store_delete_error",
                )
