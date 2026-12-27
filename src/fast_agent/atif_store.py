"""Opt-in ATIF SDK store for published fast-agent captures, not chat histories."""

from __future__ import annotations

import gzip
import json
import os
import re
import stat
import zlib
from contextlib import closing, contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import atif
from atif.adapters import AdapterInfo, SessionRef

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator
    from contextlib import AbstractContextManager
    from typing import BinaryIO

    from atif.adapters import ConvertOptions, PathLike, StoreSession

_JOURNAL = ".atif-e.jsonl"


def _identity(stream: BinaryIO, kind: str, *, compressed: bool) -> tuple[str, str]:
    # Native files start with meta and the session. Bound discovery even if
    # someone drops unrelated files into the directory.
    with gzip.GzipFile(fileobj=stream, mode="rb") if compressed else nullcontext(stream) as source:
        header = json.loads(source.readline(1024 * 1024))
        row = json.loads(source.readline(64 * 1024))
    events = kind == "events"
    session = (row["event"] if events else row)["session"]
    ext = session["extensions"]["ai.fast-agent"]
    producer = ext["producer"]
    run_id = ext["run_id"]
    if not (
        header["type"] == "meta"
        and header["meta"]["schema_version"] == "ATIF-v2.0"
        and header["meta"]["document_type"] == kind
        and row["type"] == ("event" if events else "session")
        and isinstance(row["session_id"], str)
        and row["session_id"]
        and producer["name"] == "fast-agent"
        and producer["capture_mode"] == "direct"
        and producer["event_producer"] is True
        and re.fullmatch("[a-f0-9]{32}", run_id)
    ):
        raise ValueError("Not a direct fast-agent capture")
    return run_id, row["session_id"]


def _check_finding(finding: atif.Finding) -> None:
    if finding.severity.at_least("WARNING"):
        raise ValueError(f"Invalid capture: {finding.rule_id}")


class _Directory:
    def __init__(self, root: Path | None) -> None:
        self.root = root
        self.fd: int | None = None
        if root is not None and os.open in os.supports_dir_fd:
            self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def close(self) -> None:
        self.root = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    @contextmanager
    def _file(self, name: str, expected: os.stat_result | None = None) -> Generator[BinaryIO]:
        assert self.root is not None
        path = name if self.fd is not None else self.root / name
        info = os.lstat(path, dir_fd=self.fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("Expected a regular file without links")
        if expected is not None and not os.path.samestat(expected, info):
            raise ValueError("Capture changed since discovery")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags, dir_fd=self.fd), "rb") as stream:
            if not os.path.samestat(info, os.fstat(stream.fileno())):
                raise ValueError("Capture changed during access")
            yield stream

    def _captures(self) -> dict[str, tuple[str, os.stat_result]]:
        if self.root is None:
            return {}
        captures: dict[str, tuple[str, os.stat_result]] = {}
        ambiguous: set[str] = set()
        for name in os.listdir(self.fd if self.fd is not None else self.root):
            plain = name.removesuffix(".gz")
            if not plain.endswith(_JOURNAL):
                continue
            compressed = plain != name
            stem = plain.removesuffix(_JOURNAL)
            trajectory = stem + (".atif.jsonl.gz" if compressed else ".atif.jsonl")
            # Publication of the matching trajectory is the commit marker.
            # The journal can survive a crash or a failed validation.
            try:
                with self._file(name) as stream:
                    identity = _identity(stream, "events", compressed=compressed)
                    info = os.fstat(stream.fileno())
                with self._file(trajectory) as stream:
                    if _identity(stream, "trajectories", compressed=compressed) != identity:
                        continue
            except (OSError, EOFError, zlib.error, KeyError, TypeError, ValueError, RecursionError):
                continue
            run_id, _ = identity
            if run_id in captures:
                ambiguous.add(run_id)
            captures[run_id] = name, info
        for run_id in ambiguous:
            del captures[run_id]
        return captures

    def discover(self) -> list[SessionRef]:
        # The same chat session can have multiple captures. A pathless ref
        # selects one execution and keeps the SDK on its StoreSession path.
        refs = [
            SessionRef(session_id=run_id, modified_at=info.st_mtime, size=info.st_size)
            for run_id, (_, info) in self._captures().items()
        ]
        return sorted(refs, key=lambda ref: (ref.modified_at, ref.session_id), reverse=True)

    def iter_events(
        self, ref: SessionRef, *, options: ConvertOptions | None = None
    ) -> Iterator[dict[str, Any]]:
        # The CLI can reopen the store between discovery and conversion.
        # Resolve the ID here, never read a path supplied by a SessionRef.
        capture = self._captures().get(ref.session_id)
        if capture is None:
            raise FileNotFoundError("No unique published fast-agent capture for this run ID")
        name, info = capture
        with self._file(name, info) as stream:
            for record in atif.iter_raw_records(
                stream, format="v2_events", unknown="error", on_finding=_check_finding
            ):
                if record["type"] != "meta":
                    yield record


class FastAgentStore:
    """Expose immediate capture pairs in an explicitly selected directory only."""

    info = AdapterInfo(
        format="fast-agent",
        label="fast-agent captures",
        version=version("fast-agent-mcp"),
        description="Published ATIF v2 capture pairs in FAST_AGENT_ATIF_DIR or an explicit directory.",
    )
    format = info.format
    allow_empty_output = True  # Captures can finish before the first user step.

    def open(self, location: PathLike | None = None) -> AbstractContextManager[StoreSession]:
        selected = location if location is not None else os.getenv("FAST_AGENT_ATIF_DIR")
        root = Path(selected).expanduser().absolute() if selected else None
        if root is not None:
            # The selected directory itself must not be a link. System paths
            # leading to it may have aliases (e.g. /tmp on macOS).
            root = root.parent.resolve() / root.name
            if root.is_symlink() or root.is_junction() or not root.is_dir():
                root = None
        return closing(_Directory(root))
