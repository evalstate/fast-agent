from __future__ import annotations

import json
import os
import stat
import sys
from typing import TYPE_CHECKING, Any

import atif
import pytest

from fast_agent.trace.writer import Journal, journal_path

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO


def _event(event_id: str, **payload: object) -> dict[str, Any]:
    return {
        "type": "event",
        "trajectory_id": "root",
        "event": {"event_id": event_id, "timestamp": "2026-12-18T10:10:10Z", **payload},
    }


def _start() -> dict[str, Any]:
    return _event("start", trajectory={"agent": {"name": "demo"}})


def test_only_replace_exact_terminal_suffix(tmp_path: Path) -> None:
    assert (
        journal_path(tmp_path / "a.atif.jsonl.atif.jsonl") == tmp_path / "a.atif.jsonl.atif-e.jsonl"
    )
    for name in ("a.jsonl", "a.atif-e.jsonl", "a.ATIF.jsonl", "a.atif.jsonl.gz"):
        with pytest.raises(ValueError, match=r"\.atif\.jsonl"):
            Journal(tmp_path / name)
    assert not list(tmp_path.iterdir())


def test_missing_extra_fails_before_creating_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "atif", None)
    with pytest.raises(RuntimeError, match=r"fast-agent-mcp\[atif\]"):
        Journal(tmp_path / "run.atif.jsonl")
    assert not list(tmp_path.iterdir())


def test_live_prefix_and_consolidated_output(tmp_path: Path) -> None:
    output = tmp_path / "new" / "run.atif.jsonl"
    events = journal_path(output)
    journal = Journal(output)
    assert json.loads(events.read_bytes())["meta"]["document_type"] == "events"

    journal.write(_start())
    note = {"type": "extension", "extension": {"namespace": "org.example", "data": {"n": 1}}}
    journal.write(note)
    step = _event("prompt", step={"source": "user", "content": [{"type": "text", "text": "hi"}]})
    journal.write(step)
    step["event"]["step"]["content"][0]["text"] = "changed"
    prefix = events.read_bytes()
    assert prefix.endswith(b"\n")
    _, start, extension, prompt = map(json.loads, prefix.splitlines())
    assert extension == note
    assert [start["event"]["seq"], prompt["event"]["seq"]] == [1, 2]
    assert prompt["event"]["step"]["content"][0]["text"] == "hi"
    assert not output.exists()

    journal.write(_event("done", trajectory={"status": "completed"}))
    journal.finish()
    assert events.read_bytes().startswith(prefix)
    assert not atif.validate(events, format="v2_events")
    assert not atif.validate(output, format="v2_trajectories")
    records = [json.loads(line) for line in output.read_bytes().splitlines()]
    assert records[0]["meta"]["document_type"] == "trajectories"
    assert note in records
    (trajectory,) = [row["trajectory"] for row in records if row["type"] == "trajectory"]
    assert trajectory["status"] == "completed"
    assert trajectory["step_count"] == 1
    (folded,) = [row["step"] for row in records if row["type"] == "step"]
    assert folded["event_ids"] == ["prompt"]
    assert folded["content"] == [{"type": "text", "text": "hi"}]
    assert set(output.parent.iterdir()) == {events, output}
    if os.name == "posix":
        for path in (events, output):
            assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_failed_write_then_abort_preserves_prefix(tmp_path: Path) -> None:
    output = tmp_path / "run.atif.jsonl"
    events = journal_path(output)
    journal = Journal(output)
    journal.write(_start())
    prefix = events.read_bytes()
    with pytest.raises(ValueError):
        journal.write({"type": "event"})
    journal.close()
    journal.close()
    with pytest.raises(ValueError, match="closed"):
        journal.write(_start())
    with pytest.raises(ValueError, match="closed"):
        journal.finish()
    assert events.read_bytes() == prefix
    assert not output.exists()


@pytest.mark.parametrize("name", ["run.atif.jsonl", "run.atif-e.jsonl"])
def test_no_overwrite_or_resume(tmp_path: Path, name: str) -> None:
    existing = tmp_path / name
    existing.write_bytes(b"prior run")
    with pytest.raises(FileExistsError):
        Journal(tmp_path / "run.atif.jsonl")
    assert existing.read_bytes() == b"prior run"
    assert list(tmp_path.iterdir()) == [existing]


def test_destination_created_during_capture_wins(tmp_path: Path) -> None:
    output = tmp_path / "run.atif.jsonl"
    journal = Journal(output)
    journal.write(_start())
    output.write_bytes(b"another writer")
    with pytest.raises(FileExistsError):
        journal.finish()
    assert output.read_bytes() == b"another writer"
    assert set(tmp_path.iterdir()) == {journal_path(output), output}


@pytest.mark.parametrize(
    ("record", "rule"),
    [
        (_event("empty"), "schema-violation"),
        (_event("prompt", step={"source": "user"}), "consolidation-missing-agent-name"),
    ],
)
def test_reject_invalid_events_or_consolidation(
    tmp_path: Path, record: dict[str, Any], rule: str
) -> None:
    output = tmp_path / "run.atif.jsonl"
    journal = Journal(output)
    journal.write(record)
    with pytest.raises(ValueError, match=rule):
        journal.finish()
    assert list(tmp_path.iterdir()) == [journal_path(output)]


def test_recoverable_tail_is_not_publishable(tmp_path: Path) -> None:
    output = tmp_path / "run.atif.jsonl"
    journal = Journal(output)
    journal.write(_start())
    events = journal_path(output)
    with events.open("ab") as stream:
        stream.write(b'{"type":')
    with pytest.raises(ValueError):
        journal.finish()
    assert events.read_bytes().endswith(b'{"type":')
    assert not output.exists()


def test_invalid_staged_bytes_never_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run.atif.jsonl"
    journal = Journal(output)
    journal.write(_start())

    def bad_dump(document: object, dest: BinaryIO) -> None:
        assert not output.exists()
        dest.write(journal_path(output).read_bytes())  # Valid events, not trajectories.

    monkeypatch.setattr(atif, "dump", bad_dump)
    with pytest.raises(ValueError):
        journal.finish()
    assert list(tmp_path.iterdir()) == [journal_path(output)]
