"""Keep callable PTC definitions scoped to a local session, separate from ordinary data.

A private per-user key lives outside the session tree. This protects against
imported or edited session files, not processes with the same user's privileges.
A fork verifies the source before binding its independent copy to the new path.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from fast_agent.ptc.store import MAX_STORE_BYTES

# Leave room for JSON framing, escaped keys, the source-only index and helper pins.
_MAX_DOCUMENT = 2 * MAX_STORE_BYTES
_MAX_FUNCTIONS = 1024 * 1024


def read_store(path: Path) -> bytes:
    """Read a bounded, regular session file. Do not follow a replaced symlink."""
    if not hasattr(os, "O_NOFOLLOW") and path.is_symlink():
        raise ValueError("invalid PTC store link")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_DOCUMENT:
            raise ValueError("invalid PTC store file")
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError("PTC store changed during read")
        return data


def _local_key(*, create: bool) -> bytes:
    if os.name != "posix":
        raise ValueError("PTC helpers require local POSIX execution")
    root = Path(os.environ.get("XDG_STATE_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".local" / "state"
    directory = root / "fast-agent"
    key = directory / "ptc-checkpoint.key"
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise ValueError("unsafe local PTC checkpoint directory")
    if create and not key.exists():
        # Only publish a complete, private key. Concurrent first saves share the winner.
        with tempfile.NamedTemporaryFile(dir=directory) as temp:
            temp.write(secrets.token_bytes(32))
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(temp.name, key)
            except FileExistsError:
                pass
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(key, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise ValueError("unsafe local PTC checkpoint key")
        secret = stream.read(33)
    if len(secret) != 32:
        raise ValueError("invalid local PTC checkpoint key")
    return secret


@dataclass(frozen=True, slots=True)
class HelperScope:
    workspace: Path
    directory: Path
    agent: str

    def _tag(self, state: str, *, create: bool) -> str:
        context = json.dumps([str(self.workspace), str(self.directory), self.agent])
        data = context.encode() + b"\0" + state.encode()
        return hmac.digest(_local_key(create=create), data, "sha256").hex()

    def seal(self, values: str, state: str) -> str | None:
        """Attach the registry without re-encoding a potentially large data store."""
        try:
            tag = self._tag(state, create=True)
        except (OSError, ValueError, RuntimeError):
            # A raised worker error cancels the entire session save, including data.
            return None
        return values[:-1] + f',"functions":{state},"functions_mac":"{tag}"}}'

    def verify(self, document: dict[str, object]) -> str:
        tag = document.get("functions_mac")
        state = json.dumps(document["functions"], ensure_ascii=False, separators=(",", ":"))
        if (
            not isinstance(tag, str)
            or not tag.isascii()
            or len(state.encode()) > _MAX_FUNCTIONS
            or not hmac.compare_digest(tag, self._tag(state, create=False))
        ):
            raise ValueError("unverified session helpers")
        return state

    def fork(self, data: bytes, destination: Path) -> bytes:
        if b'"functions_mac"' not in data:
            return data
        try:
            document = json.loads(data)
            if not isinstance(document, dict) or "functions" not in document:
                return data
            state = self.verify(document)
            child = HelperScope(self.workspace, destination, self.agent)
            document["functions_mac"] = child._tag(state, create=False)
        except (OSError, ValueError, RuntimeError):
            # Never endorse an unverified source. Hydration will explain the skip.
            return data
        return json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode()
