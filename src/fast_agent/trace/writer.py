"""Synchronous ATIF v2 event capture and no-clobber trajectory publication."""

from __future__ import annotations

import os
from contextlib import ExitStack
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from fast_agent.trace.blobs import MediaStore

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

    from atif import Finding

_SUFFIX = ".atif.jsonl"


def journal_path(output: Path) -> Path:
    if not output.name.endswith(_SUFFIX):
        raise ValueError(f"ATIF v2 output must end in {_SUFFIX}")
    return output.with_name(output.name.removesuffix(_SUFFIX) + ".atif-e.jsonl")


def child_output(output: Path) -> Path:
    """Allocate a private sibling directory lazily; never use a worker-supplied name."""
    directory = output.with_name(output.name.removesuffix(_SUFFIX) + ".children")
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.is_junction():
        raise ValueError("ATIF child directory must not be a link")
    if os.name == "posix":
        info = directory.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("ATIF child directory must be private to this user")
    return directory / f"{uuid4().hex}{_SUFFIX}"


def _private_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _check_finding(finding: Finding) -> None:
    # Recovery (e.g. dropping a torn tail or duplicate event) is not publication.
    if finding.severity.at_least("WARNING"):
        location = f" at line {finding.line}" if finding.line is not None else ""
        raise ValueError(f"ATIF v2 {finding.rule_id}{location}")


class Journal:
    """One execution's private journal. The caller serializes writes and finalization."""

    def __init__(self, output: Path) -> None:
        # Resolve only the caller-selected directory, never the output filename
        # or any path component supplied by a recording.
        self._output = output.parent.resolve() / output.name
        self._media = MediaStore(self._output.parent)
        self._events = journal_path(self._output)
        from atif import EventWriter

        if self._output.exists(follow_symlinks=False):
            raise FileExistsError(f"ATIF v2 output already exists: {output}")
        self._output.parent.mkdir(parents=True, exist_ok=True)

        with ExitStack() as stack:
            self._stream = stack.enter_context(open(self._events, "xb", opener=_private_opener))
            self._writer = stack.enter_context(EventWriter(self._stream, mode="x", auto_seq=True))
            self._resources = stack.pop_all()

    @property
    def output(self) -> Path:
        return self._output

    def write(self, record: dict[str, Any]) -> None:
        """Serialize and flush one complete record to the kernel (not fsync)."""
        if self._stream.closed:
            raise ValueError("ATIF v2 journal is already closed")
        self._writer.write(self._media.externalize(record))

    def _verify_media(self, path: Path | str) -> None:
        # Verify persisted references, not the pre-serialization objects. Use
        # fresh state for each pass: files can change between the two reads.
        import atif

        store = MediaStore(self._output.parent)
        for record in atif.iter_raw_records(path, unknown="error", on_finding=_check_finding):
            store.verify(record)

    def close(self) -> None:
        """Close without publishing; retain the journal even on failure."""
        self._resources.close()

    def finish(self) -> None:
        """Close and validate both wire documents before making the batch visible."""
        if self._stream.closed:
            raise ValueError("ATIF v2 journal is already closed")
        self.close()

        import atif

        for finding in atif.validate(self._events, format="v2_events"):
            _check_finding(finding)
        self._verify_media(self._events)
        records = atif.iter_records(
            self._events, format="v2_events", unknown="error", on_finding=_check_finding
        )
        document = atif.consolidate(records, on_finding=_check_finding)

        with NamedTemporaryFile(dir=self._output.parent, delete_on_close=False) as staging:
            atif.dump(document, cast("BinaryIO", staging.file))
            staging.close()
            for finding in atif.validate(staging.name, format="v2_trajectories"):
                _check_finding(finding)
            self._verify_media(staging.name)
            # Unlike replace(), link fails atomically if another writer won the race.
            self._output.hardlink_to(staging.name)
