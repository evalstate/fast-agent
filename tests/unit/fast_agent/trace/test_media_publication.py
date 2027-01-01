"""Journal round trips for caller-supplied ATIF media references, not capture policy."""

from __future__ import annotations

from base64 import b64encode
from contextlib import closing
from hashlib import sha256
from typing import TYPE_CHECKING

import atif
import pytest
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument

from fast_agent.trace.writer import Journal, journal_path

if TYPE_CHECKING:
    from pathlib import Path

    from atif.v2 import Step, StepEvent

pytestmark = pytest.mark.unit

_NAMESPACE = "ai.fast-agent"
_MIME = "application/octet-stream"


def _event(event_id: str, **payload: object) -> dict[str, object]:
    return {
        "type": "event",
        "trajectory_id": "run",
        "event": {"event_id": event_id, "timestamp": "2026-12-21T10:00:00Z", **payload},
    }


def _document_part(
    source: dict[str, object], occurrence_id: str, retention: str
) -> dict[str, object]:
    return {
        "type": "document",
        "source": source,
        "extensions": {
            _NAMESPACE: {
                "version": 1,
                "media_version": 1,
                "occurrence_id": occurrence_id,
                "retention": retention,
            }
        },
    }


def _publish(output: Path, *events: dict[str, object]) -> None:
    with closing(Journal(output)) as journal:
        journal.write(_event("start", trajectory={"agent": {"name": "demo"}}))
        for event in events:
            journal.write(event)
        journal.finish()


def _read_steps(output: Path) -> tuple[list[StepEvent], Step]:
    events = atif.load(journal_path(output), format="v2_events", unknown="error")
    published = atif.load(output, format="v2_trajectories", unknown="error")
    assert isinstance(events, AtifEventsDocument)
    assert isinstance(published, AtifTrajectoriesDocument)
    (run,) = published.trajectories
    (step,) = run.steps
    return [row.event.step for row in events.events if row.event.step is not None], step


def test_journal_preserves_digest_only_media_without_a_blob(tmp_path: Path) -> None:
    output = tmp_path / "run.atif.jsonl"
    payload = b"digest-only fixture\x00"
    descriptor: dict[str, object] = {
        "media_type": _MIME,
        "digest": f"urn:sha256:{sha256(payload).hexdigest()}",
        "size_bytes": len(payload),
    }
    _publish(
        output,
        _event(
            "prompt",
            step={"source": "user", "content": [_document_part(descriptor, "m17", "digest_only")]},
        ),
    )

    (prompt,), step = _read_steps(output)
    for owner in (prompt, step):
        assert owner.source == "user"
        (part,) = owner.content
        assert part.type == "document"
        assert part.source is not None
        assert part.source.model_dump(exclude_none=True) == descriptor
        assert part.extensions is not None
        assert part.extensions[_NAMESPACE]["occurrence_id"] == "m17"
        assert part.extensions[_NAMESPACE]["retention"] == "digest_only"
    assert set(tmp_path.iterdir()) == {journal_path(output), output}


@pytest.mark.parametrize("suffix", ["", ".gz"])
def test_journal_folds_repeated_blob_occurrences_and_survives_relocation(
    tmp_path: Path, suffix: str
) -> None:
    capture_dir = tmp_path / "capture"
    payload = b"shared blob fixture\xff"
    hex_digest = sha256(payload).hexdigest()
    uri = f"blobs/sha256/{hex_digest[:2]}/{hex_digest}"
    blob = capture_dir / uri
    # The fixture supplies the file: Journal accepts references but does not store blobs.
    blob.parent.mkdir(parents=True)
    blob.write_bytes(payload)
    for parent in (blob.parent, blob.parent.parent, blob.parent.parent.parent):
        parent.chmod(0o700)
    blob.chmod(0o600)
    descriptor: dict[str, object] = {
        "media_type": _MIME,
        "digest": f"urn:sha256:{hex_digest}",
        "size_bytes": len(payload),
        "uri": uri,
    }
    output = capture_dir / f"run.atif.jsonl{suffix}"
    _publish(
        output,
        _event(
            "first",
            response_id="reply",
            step={"source": "agent", "content": [_document_part(descriptor, "m01", "blob")]},
        ),
        _event(
            "second",
            response_id="reply",
            step={
                "source": "agent",
                "content": [
                    {"type": "text", "text": "again"},
                    _document_part(descriptor, "m02", "blob"),
                ],
            },
        ),
    )

    relocated = capture_dir.rename(tmp_path / "relocated") / output.name
    assert not output.exists()
    (first, second), step = _read_steps(relocated)
    assert [part.type for part in first.content] == ["document"]
    assert [part.type for part in second.content] == ["text", "document"]
    assert step.event_ids == ["first", "second"]
    assert [part.type for part in step.content] == ["document", "text", "document"]
    assert step.content[1].text == "again"
    for trace_path, media in (
        (journal_path(relocated), (first.content[0], second.content[1])),
        (relocated, (step.content[0], step.content[2])),
    ):
        for part, occurrence_id in zip(media, ("m01", "m02"), strict=True):
            assert part.extensions is not None
            assert part.extensions[_NAMESPACE]["occurrence_id"] == occurrence_id
            assert part.extensions[_NAMESPACE]["retention"] == "blob"
            assert part.source is not None
            assert part.source.model_dump(exclude_none=True) == descriptor
            assert part.source.uri is not None
            resolved = (trace_path.parent / part.source.uri).read_bytes()
            assert resolved == payload
            assert part.source.digest == f"urn:sha256:{sha256(resolved).hexdigest()}"
            assert part.source.size_bytes == len(resolved)


@pytest.mark.parametrize("slices", [1, 2], ids=["oversized-event", "oversized-folded-step"])
def test_publication_bounds_media_before_folding(tmp_path: Path, slices: int) -> None:
    """Both inputs exceed the default SDK line cap if inlined on one step."""
    output = tmp_path / "large.atif.jsonl"
    raw = b"x" * (12 * 1024 * 1024 // slices + 1)
    digest = sha256(raw).hexdigest()
    source: dict[str, object] = {
        "media_type": _MIME,
        "uri": f"data:{_MIME};base64,{b64encode(raw).decode('ascii')}",
    }
    events = [
        _event(
            f"slice-{i}",
            response_id="reply",
            step={"source": "agent", "content": [_document_part(source, f"m{i}", "inline")]},
        )
        for i in range(slices)
    ]
    _publish(output, *events)
    journal_steps, step = _read_steps(output)
    assert len(journal_steps) == len(step.content) == slices
    expected_uri = f"blobs/sha256/{digest[:2]}/{digest}"
    blobs = [p for p in (output.parent / "blobs").rglob("*") if p.is_file()]
    assert blobs == [tmp_path / expected_uri]
    assert blobs[0].read_bytes() == raw
    for item, part in zip(journal_steps, step.content, strict=True):
        assert item.content[0].source == part.source
        assert part.source and part.source.uri == expected_uri
        assert part.source.size_bytes == len(raw)
        assert part.source.digest == "urn:sha256:" + digest
        assert part.extensions and part.extensions[_NAMESPACE]["retention"] == "blob"
    for path in (output, journal_path(output)):
        assert path.stat().st_size < 16 * 1024
        assert not atif.validate(path)


def test_corrupt_blob_after_journal_write_blocks_publication(tmp_path: Path) -> None:
    output = tmp_path / "damaged.atif.jsonl"
    source: dict[str, object] = {"media_type": _MIME, "uri": f"data:{_MIME};base64,YWJj"}
    with closing(Journal(output)) as journal:
        journal.write(_event("start", trajectory={"agent": {"name": "demo"}}))
        journal.write(
            _event(
                "user", step={"source": "user", "content": [_document_part(source, "m", "inline")]}
            )
        )
        digest = sha256(b"abc").hexdigest()
        blob = tmp_path / "blobs" / "sha256" / digest[:2] / digest
        blob.write_bytes(b"xyz")
        with pytest.raises(ValueError, match="digest"):
            journal.finish()
    assert not output.exists()
    assert journal_path(output).exists()
