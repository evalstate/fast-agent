"""Synchronous ATIF v2 event capture and no-clobber trajectory publication."""

from __future__ import annotations

import os
from contextlib import ExitStack
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

    from atif import Finding

_SUFFIX = ".atif.jsonl"


def journal_path(output: Path) -> Path:
    if not output.name.endswith(_SUFFIX):
        raise ValueError(f"ATIF v2 output must end in {_SUFFIX}")
    return output.with_name(output.name.removesuffix(_SUFFIX) + ".atif-e.jsonl")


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
        self._output = output.absolute()
        self._events = journal_path(self._output)
        try:
            from atif import EventWriter
        except ImportError as exc:
            raise RuntimeError("ATIF v2 output requires fast-agent-mcp[atif]") from exc

        if self._output.exists(follow_symlinks=False):
            raise FileExistsError(f"ATIF v2 output already exists: {output}")
        self._output.parent.mkdir(parents=True, exist_ok=True)

        with ExitStack() as stack:
            self._stream = stack.enter_context(open(self._events, "xb", opener=_private_opener))
            self._writer = stack.enter_context(EventWriter(self._stream, mode="x", auto_seq=True))
            self._resources = stack.pop_all()

    def write(self, record: dict[str, Any]) -> None:
        """Serialize and flush one complete record to the kernel (not fsync)."""
        self._writer.write(record)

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
        records = atif.iter_records(
            self._events, format="v2_events", unknown="error", on_finding=_check_finding
        )
        document = atif.consolidate(records, on_finding=_check_finding)

        with NamedTemporaryFile(dir=self._output.parent, delete_on_close=False) as staging:
            atif.dump(document, cast("BinaryIO", staging.file))
            staging.close()
            for finding in atif.validate(staging.name, format="v2_trajectories"):
                _check_finding(finding)
            # Unlike replace(), link fails atomically if another writer won the race.
            self._output.hardlink_to(staging.name)
