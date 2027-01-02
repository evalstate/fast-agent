"""Opt-in physical layout. One immutable, bounded Zstandard frame per sealed group.

Never pack user objects or delete a previously published file. The reverse tip
chain is the index. It must verify even with no checkpoint or an older pinned
reader using the loose files. No probing for alternative representations.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from . import local, wire
from .records import Ref

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

    from .local import Snapshot

WIDTH = 64


def codec() -> ModuleType:
    try:
        # Optional in Python 3.14+; loose journals must still work on 3.12.
        return import_module("compression.zstd")
    except ImportError as exc:
        raise NotImplementedError(
            "packed journals require Python 3.14+ with compression.zstd"
        ) from exc


def filename(tip: wire.Tip) -> str:
    return tip.commit_id + (".pack" if tip.pack else ".jsonl")


def seal(snapshot: Snapshot, manifest: wire.Manifest, data: bytes) -> tuple[wire.Manifest, bytes]:
    """Stage the 64th commit as a pack instead of as another loose segment."""
    tip = manifest.tip
    assert tip is not None
    previous = snapshot.chain[-(WIDTH - 1) :]
    total = len(data) + sum(t.segment.size for t in previous)
    if total > wire.MAX_SEGMENT:
        return manifest, data
    with (
        local._verify("cannot seal journal prefix"),
        local.directory(snapshot.path) as folder,
        local.directory("journal", parent=folder) as segments,
    ):
        chunks = [
            local.read_file(segments, filename(t), wire.MAX_SEGMENT, t.segment) for t in previous
        ]
    raw = b"".join((*chunks, data))
    blob = codec().compress(raw, level=1)
    if len(blob) >= total:
        return manifest, data
    packed = tip.model_copy(update={"pack": Ref.of(blob)})
    return manifest.model_copy(update={"tip": packed}), blob


def _unpack(blob: bytes) -> bytes:
    zstd = codec()
    # RFC 8878 §3.1.1.1: a single-segment frame uses its content size as
    # window. For other frames check the descriptor too; a one-shot decode
    # can bypass the streaming library's window_log_max allocation check.
    if (
        len(blob) < 6
        or not blob.startswith(b"\x28\xb5\x2f\xfd")
        or (not blob[4] & 0x20 and blob[5] > (23 - 10) << 3)
    ):
        raise ValueError("invalid packed journal header or window")
    try:
        info = zstd.get_frame_info(blob)
        size = info.decompressed_size
        if size is None or not 0 < size <= wire.MAX_SEGMENT or info.dictionary_id:
            raise ValueError("invalid packed journal frame")
        reader = zstd.ZstdDecompressor(options={zstd.DecompressionParameter.window_log_max: 23})
        raw = reader.decompress(blob, max_length=size + 1)
        if not reader.eof or reader.unused_data or len(raw) != size:
            raise ValueError("invalid packed journal length")
    except (zstd.ZstdError, EOFError) as exc:
        raise ValueError("invalid packed journal") from exc
    return raw


class Reader:
    """Verify physical representations in either replay direction, one pack at a time."""

    def __init__(self, directory: local.Directory, manifest: wire.Manifest) -> None:
        self._directory = directory
        self._offset = manifest.offset
        self._enabled = manifest.layout is not None
        if self._enabled:
            codec()
        self._data = b""
        self._end = self._remaining = 0

    def segment(self, tip: wire.Tip) -> bytes:
        if tip.pack is not None:
            if not self._enabled or self._remaining or (tip.sequence - self._offset) % WIDTH:
                raise ValueError("unexpected pack boundary")
            blob = local.read_file(self._directory, filename(tip), wire.MAX_SEGMENT, tip.pack)
            self._data = _unpack(blob)
            self._end = len(self._data)
            self._remaining = WIDTH
        if not self._remaining:
            return local.read_file(self._directory, filename(tip), wire.MAX_SEGMENT, tip.segment)

        start = self._end - tip.segment.size
        self._remaining -= 1
        if start < 0 or tip.segment.size == 0 or bool(start) != bool(self._remaining):
            raise ValueError("invalid packed segment bounds")
        data = self._data[start : self._end]
        if not tip.segment.matches(data):
            raise ValueError("packed segment digest mismatch")
        self._end = start
        if not start:
            self._data = b""
        return data

    def forward(self, chain: tuple[wire.Tip, ...]) -> Iterator[bytes]:
        width = WIDTH if self._enabled else 1
        for start in range(0, len(chain), width):
            tips = chain[start : start + width]
            seal = tips[-1]
            if any(tip.pack is not None for tip in tips[:-1]):
                raise ValueError("unexpected pack boundary")
            if seal.pack is None:
                for tip in tips:
                    yield local.read_file(
                        self._directory, filename(tip), wire.MAX_SEGMENT, tip.segment
                    )
                continue
            if not self._enabled or len(tips) != WIDTH:
                raise ValueError("unexpected pack boundary")
            blob = local.read_file(self._directory, filename(seal), wire.MAX_SEGMENT, seal.pack)
            raw = _unpack(blob)
            if sum(tip.segment.size for tip in tips) != len(raw):
                raise ValueError("invalid packed segment bounds")
            cursor = 0
            for tip in tips:
                end = cursor + tip.segment.size
                data = raw[cursor:end]
                if not data or not tip.segment.matches(data):
                    raise ValueError("packed segment digest mismatch")
                yield data
                cursor = end
