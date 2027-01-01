"""ATIF's trial-local media dependencies, without providers or live traces."""

from __future__ import annotations

import base64
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from threading import Barrier
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.trace import blobs
from fast_agent.trace.blobs import MediaStore

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

_NAMESPACE = "ai.fast-agent"
_MIME = "application/octet-stream"


def _inline(raw: bytes) -> dict[str, Any]:
    return {
        "type": "document",
        "source": {
            "media_type": _MIME,
            "uri": f"data:{_MIME};base64,{base64.b64encode(raw).decode()}",
        },
    }


def _event(part: dict[str, Any]) -> dict[str, Any]:
    return {"type": "event", "event": {"step": {"source": "user", "content": [part]}}}


def _receipt(output: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
    return {
        "type": "extension",
        "extension": {
            "namespace": _NAMESPACE,
            "data": {"kind": "action.received", "output": output, **fields},
        },
    }


def _part(record: dict[str, Any]) -> dict[str, Any]:
    return record["event"]["step"]["content"][0]


def _reference(raw: bytes) -> dict[str, Any]:
    digest = sha256(raw).hexdigest()
    return {
        "size_bytes": len(raw),
        "media_type": _MIME,
        "digest": f"urn:sha256:{digest}",
        "uri": f"blobs/sha256/{digest[:2]}/{digest}",
    }


def _blob(tmp_path: Path, record: dict[str, Any]) -> Path:
    return tmp_path / _part(record)["source"]["uri"]


def test_externalizing_native_media_copies_only_changed_branches(tmp_path: Path) -> None:
    raw = b"some exact bytes\x00\xff"
    part = _inline(raw)
    part["source"].update(filename="not-a-path/ignored.bin", duration_sec=2)
    part["extensions"] = {
        _NAMESPACE: {"version": 1, "media_version": 1, "origin": "user", "occurrence_id": "m1"},
        "other": {"color": "blue"},
    }
    text = {"type": "text", "text": "ordinary text"}
    event = _event(part)
    event["event"]["step"]["content"].append(text)
    original = deepcopy(event)
    store = MediaStore(tmp_path)

    result = store.externalize(event)

    assert event == original
    assert result["event"]["step"]["content"][1] is text
    converted = _part(result)
    assert converted["source"] == {
        **_reference(raw),
        "filename": "not-a-path/ignored.bin",
        "duration_sec": 2,
    }
    assert converted["extensions"] == {
        _NAMESPACE: {**part["extensions"][_NAMESPACE], "retention": "blob"},
        "other": {"color": "blue"},
    }
    blob = _blob(tmp_path, result)
    assert blob.read_bytes() == raw
    assert blob.stat().st_nlink == 1
    if os.name == "posix":
        assert blob.stat().st_mode & 0o077 == 0
        for directory in (blob.parent, blob.parent.parent, tmp_path / "blobs"):
            assert directory.stat().st_mode & 0o077 == 0
    assert store.externalize(result) is result
    store.verify(result)
    moved_root = tmp_path / "relocated"
    moved_root.mkdir()
    (tmp_path / "blobs").rename(moved_root / "blobs")
    MediaStore(moved_root).verify({"type": "step", "step": result["event"]["step"]})


def test_only_known_media_owners_are_visited(tmp_path: Path) -> None:
    raw = b"retained tool result"
    part = _inline(raw)
    decoy = _inline(b"untrusted media-shaped JSON")
    decoy["source"]["uri"] = "../this-must-not-be-read"
    data = {"type": "data", "data": {"source": decoy["source"], "output": [decoy]}}
    action = {"output": [part, data], "arguments": {"content": [decoy]}}
    diagnostic = _receipt([decoy], kind="tool_result_hook", media_version=1)
    other_namespace = _receipt([decoy], media_version=1)
    other_namespace["extension"]["namespace"] = "example.other"
    step_event = {"type": "event", "event": {"step": {"actions": [action]}}}
    action_event = {"type": "event", "event": {"action": action}}
    store = MediaStore(tmp_path)

    result_step = store.externalize(step_event)
    result_action = store.externalize(action_event)
    result_receipt = store.externalize(_receipt([part, data]))

    receipt = result_receipt["extension"]["data"]
    assert receipt["media_version"] == 1
    for output in (
        result_step["event"]["step"]["actions"][0]["output"],
        result_action["event"]["action"]["output"],
        receipt["output"],
    ):
        assert output[0]["source"] == _reference(raw)
        assert output[1] is data
    assert result_action["event"]["action"]["arguments"] is action["arguments"]
    for ignored in (diagnostic, other_namespace):
        assert store.externalize(ignored) is ignored
        store.verify(ignored)
    for record in (result_step, result_action, result_receipt):
        store.verify(record)

    blob = tmp_path / _reference(raw)["uri"]
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == [blob]
    blob.unlink()
    for record in (result_step, result_action, result_receipt):
        with pytest.raises(FileNotFoundError):
            store.verify(record)


def test_staged_media_only_owns_the_prepared_blob(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    raw = b"prepared pdf"
    source = _reference(raw)
    item = {
        "source_kind": "inline",
        "origin": "attach_media",
        "index": 0,
        "action_id": "a1",
        "ordinal": 0,
        "occurrence_id": "m1",
        "mime_type": _MIME,
        "size_bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "source": {**source, **_inline(raw)["source"]},
        "retention": "inline",
        "transforms": [{"before": {"source": _reference(b"not retained")}}],
    }

    def record(**changes: object) -> dict[str, Any]:
        return _receipt(
            [], kind="tool_media", version=1, media_version=1, media=[{**item, **changes}]
        )

    written = store.externalize(record())
    (entry,) = written["extension"]["data"]["media"]
    assert entry == {**item, "source": source, "retention": "blob"}
    store.verify(written)
    assert store.verified_blob_uris() == (source["uri"],)
    assert store.externalize(written) is written
    for changes in (
        {"sha256": "0" * 64},
        {"size_bytes": 100},
        {"mime_type": "image/png"},
        {"source_kind": "url"},
        {"origin": "other"},
        {"action_id": ""},
        {"ordinal": False},
        {"occurrence_id": None},
        {"source": {**source, "url": "ignored"}},
        {"source": {**source, "filename": 1}},
        {"retention": "digest_only"},
        {"source": {**source, "uri": "../untrusted"}},
    ):
        with pytest.raises(ValueError):
            store.verify(record(**{**entry, **changes}))
    for key in ("media_version", "version"):
        bad = deepcopy(written)
        del bad["extension"]["data"][key]
        with pytest.raises(ValueError):
            store.verify(bad)
    with pytest.raises(ValueError):
        store.verify(record())  # transient inline content is never a valid staged recording
    blob = tmp_path / source["uri"]
    assert blob.read_bytes() == raw
    blob.write_bytes(b"x" * len(raw))
    with pytest.raises(ValueError):
        MediaStore(tmp_path).verify(written)
    blob.unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        MediaStore(tmp_path).verify(written)


def test_text_and_digest_only_do_not_create_a_blob_tree(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    for part in (
        {"type": "text", "text": "hi"},
        {"source": {"media_type": _MIME, "digest": "urn:sha256:" + "a" * 64}},
    ):
        record = _event(part)
        assert store.externalize(record) is record
        store.verify(record)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"uri": f"data:{_MIME};base64,YQ==="}, "base64"),
        ({"uri": f"data:{_MIME};base64,YR=="}, "base64"),  # Nonzero pad bits.
        ({"uri": f"data:{_MIME};base64,YQ==\n"}, "base64"),
        ({"uri": f"data:{_MIME};base64,YQ%3D%3D"}, "base64"),
        ({"uri": "data:image/png;base64,YQ=="}, "media type"),
        ({"digest": "urn:sha256:" + "0" * 64}, "digest mismatch"),
        ({"size_bytes": 2}, "size mismatch"),
        ({"size_bytes": True}, "Invalid ATIF media size"),
    ],
)
def test_invalid_inline_media_is_never_published(
    tmp_path: Path, changes: dict[str, Any], error: str
) -> None:
    part = _inline(b"a")
    part["source"].update(changes)
    with pytest.raises(ValueError, match=error):
        MediaStore(tmp_path).externalize(_event(part))
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


@pytest.mark.parametrize(
    "path_edit",
    [
        lambda uri: f"../{uri}",
        lambda uri: f"/{uri}",
        lambda uri: f"https://example.invalid/{uri}",
        lambda uri: uri.replace("/", "\\"),
        lambda uri: uri.replace("/sha256/", "/%73ha256/"),
        lambda uri: uri.replace("/sha256/", "/sha256/./"),
        lambda uri: uri.replace("/sha256/", "//sha256/"),
        lambda uri: f"{uri}#fragment",
        lambda uri: uri.upper(),
        lambda uri: "blobs/sha256/00/" + uri.rsplit("/", 1)[1],
    ],
)
def test_uri_must_be_exactly_the_digest_path(tmp_path: Path, path_edit) -> None:
    store = MediaStore(tmp_path)
    record = store.externalize(_event(_inline(b"check URI")))
    source = _part(record)["source"]
    source["uri"] = path_edit(source["uri"])
    with pytest.raises(ValueError, match="canonical"):
        store.externalize(record)
    with pytest.raises(ValueError, match="canonical"):
        store.verify(record)


def test_file_reuse_is_verified_and_never_clobbers_corruption(tmp_path: Path) -> None:
    raw = b"a" * 100_000
    draft = _event(_inline(raw))
    store = MediaStore(tmp_path)
    record = store.externalize(draft)
    blob = _blob(tmp_path, record)
    tampered = b"x" + raw[1:]
    blob.write_bytes(tampered)

    with pytest.raises(ValueError, match="digest mismatch"):
        store.externalize(draft)
    assert blob.read_bytes() == tampered
    with pytest.raises(ValueError, match="digest mismatch"):
        store.verify(record)
    blob.write_bytes(b"")
    with pytest.raises(ValueError, match="size mismatch"):
        store.verify(record)
    assert not list((tmp_path / "blobs").glob(".stage-*"))


def test_multiple_independent_writers_converge_on_one_verified_file(tmp_path: Path) -> None:
    raw = b"concurrent fixture\x00" * 10_000
    start = Barrier(8)

    def write() -> dict[str, Any]:
        store = MediaStore(tmp_path)
        start.wait(timeout=10)
        record = store.externalize(_event(_inline(raw)))
        store.verify(record)
        return record

    with ThreadPoolExecutor(max_workers=8) as executor:
        records = list(executor.map(lambda _: write(), range(8)))
    assert records[1:] == records[:-1]
    blob = _blob(tmp_path, records[0])
    assert blob.read_bytes() == raw
    assert blob.stat().st_nlink == 1
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == [blob]


def test_interrupted_publish_never_leaves_a_visible_partial_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _event(_inline(b"interrupted"))

    def fail(*args, **kwargs):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename" if os.name == "nt" else "link", fail)
        with pytest.raises(OSError, match="interrupted"):
            MediaStore(tmp_path).externalize(record)
        assert not any(path.is_file() for path in tmp_path.rglob("*"))
    assert _blob(tmp_path, MediaStore(tmp_path).externalize(record)).read_bytes() == b"interrupted"


@pytest.mark.parametrize("segment", ["blobs", "sha256", "shard", "file"])
def test_no_links_are_followed_inside_the_blob_tree(tmp_path: Path, segment: str) -> None:
    store = MediaStore(tmp_path)
    draft = _event(_inline(b"local"))
    record = store.externalize(draft)
    blob = _blob(tmp_path, record)
    compromised = {
        "file": blob,
        "shard": blob.parent,
        "sha256": blob.parent.parent,
        "blobs": tmp_path / "blobs",
    }[segment]
    is_dir = compromised.is_dir()
    saved = compromised.rename(tmp_path / "outside")
    try:
        compromised.symlink_to(saved, target_is_directory=is_dir)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    with pytest.raises(ValueError, match=r"link"):
        store.verify(record)
    with pytest.raises(ValueError, match=r"link"):
        store.externalize(draft)


def test_hard_linked_blob_is_rejected_even_if_bytes_match(tmp_path: Path) -> None:
    store = MediaStore(tmp_path)
    draft = _event(_inline(b"aliased"))
    record = store.externalize(draft)
    blob = _blob(tmp_path, record)
    try:
        (tmp_path / "alias").hardlink_to(blob)
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {exc}")

    with pytest.raises(ValueError, match="without links"):
        store.verify(record)
    with pytest.raises(ValueError, match="without links"):
        store.externalize(draft)


@pytest.mark.skipif(os.name != "posix", reason="POSIX store permissions")
@pytest.mark.parametrize("exposed", ["directory", "file"])
def test_nonprivate_storage_is_not_reused(tmp_path: Path, exposed: str) -> None:
    store = MediaStore(tmp_path)
    draft = _event(_inline(b"unsafe reuse"))
    record = store.externalize(draft)
    blob = _blob(tmp_path, record)
    if exposed == "directory":
        blob.parent.chmod(0o755)
    else:
        blob.chmod(0o644)
    for reference in (record, draft):
        with pytest.raises(ValueError, match="private"):
            store.externalize(reference)


@pytest.mark.parametrize("version", [0, 2, True, "1", None])
def test_unsupported_media_contracts_are_rejected(tmp_path: Path, version: object) -> None:
    store = MediaStore(tmp_path)
    part = _part(store.externalize(_event(_inline(b"version check"))))
    session = {"extensions": {_NAMESPACE: {"media_version": version}}}
    for record in (
        {"type": "event", "event": {"session": session}},
        {"type": "session", "session": session},
        _receipt([part], media_version=version),
        _event({**part, "extensions": session["extensions"]}),
    ):
        with pytest.raises(ValueError, match="Unsupported"):
            store.verify(record)
    with pytest.raises(ValueError, match="Unsupported"):
        store.verify(_receipt([part]))


def test_limits_count_distinct_retained_bytes_in_each_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(blobs, "_MAX_FILE_BYTES", 4)
    monkeypatch.setattr(blobs, "_MAX_TRACE_BYTES", 6)
    store = MediaStore(tmp_path)
    same = _event(_inline(b"abcd"))
    first = store.externalize(same)
    assert store.externalize(same) == first
    store.verify(first)
    store.verify(first)
    # Valid base64 of five bytes can have the same encoded length as four.
    with pytest.raises(ValueError, match="per-file byte limit"):
        store.externalize(_event(_inline(b"abcde")))
    third = _event(_inline(b"xyz"))
    with pytest.raises(ValueError, match="distinct-byte limit"):
        store.externalize(third)
    assert not (tmp_path / _reference(b"xyz")["uri"]).exists()
    stored_in_another_trace = MediaStore(tmp_path).externalize(third)
    with pytest.raises(ValueError, match="distinct-byte limit"):
        store.verify(stored_in_another_trace)
    assert MediaStore(tmp_path).externalize(third) == stored_in_another_trace
