"""Trial-local storage for the media bytes retained by fast-agent's ATIF trace."""

from __future__ import annotations

import base64
import hashlib
import os
import re
import stat
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from pathlib import Path

if os.name == "posix":
    import fcntl

_NAMESPACE = "ai.fast-agent"
_DIGEST_PREFIX = "urn:sha256:"
_DIGEST = re.compile(r"urn:sha256:[a-f0-9]{64}")
_MEDIA_TYPE = re.compile(
    r"[a-zA-Z0-9][a-zA-Z0-9!#$&^_.+-]{0,126}/[a-zA-Z0-9][a-zA-Z0-9!#$&^_.+-]{0,126}"
)
_MEDIA_PARTS = ("image", "audio", "video", "document")
_CHUNK = 64 * 1024
_MAX_FILE_BYTES = 64 << 20
_MAX_TRACE_BYTES = 256 << 20
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
_Object = dict[str, Any]


def _object(owner: _Object, key: str, visit: Callable[[_Object], _Object]) -> _Object:
    value = owner.get(key)
    if isinstance(value, dict) and (updated := visit(value)) is not value:
        return {**owner, key: updated}
    return owner


def _array(owner: _Object, key: str, visit: Callable[[_Object], _Object]) -> _Object:
    value = owner.get(key)
    if not isinstance(value, list):
        return owner
    updated = None
    for i, item in enumerate(value):
        if isinstance(item, dict) and (replacement := visit(item)) is not item:
            if updated is None:
                updated = value.copy()
            updated[i] = replacement
    return owner if updated is None else {**owner, key: updated}


def _walk(record: _Object, visit: Callable[[_Object], _Object], *, writing: bool) -> _Object:
    # This is an allowlist, not a recursive walk into tool JSON or observations.
    def action(value: _Object) -> _Object:
        return _array(value, "output", visit)

    def step(value: _Object) -> _Object:
        return _array(_array(value, "content", visit), "actions", action)

    def session(value: _Object) -> _Object:
        provenance = _provenance(value)
        if "media_version" in provenance:
            _check_version(provenance["media_version"])
        return value

    def event(value: _Object) -> _Object:
        session_patch = value.get("session")
        if isinstance(session_patch, dict):
            session(session_patch)
        return _object(_object(value, "step", step), "action", action)

    def receipt(data: _Object) -> _Object:
        if data.get("kind") == "tool_media":
            return _staged_media(data, visit, writing=writing)
        if data.get("kind") != "action.received":
            return data
        output = data.get("output", [])
        if not isinstance(output, list):
            raise ValueError("ATIF action receipt output must be an array")
        has_media = any(
            isinstance(part, dict) and ("source" in part or part.get("type") in _MEDIA_PARTS)
            for part in output
        )
        if has_media and (not writing or "media_version" in data):
            _check_version(data.get("media_version"))
        result = action(data)
        return {**result, "media_version": 1} if writing and "media_version" not in data else result

    def extension(value: _Object) -> _Object:
        return _object(value, "data", receipt) if value.get("namespace") == _NAMESPACE else value

    match record.get("type"):
        case "event":
            return _object(record, "event", event)
        case "step" if not writing:
            return _object(record, "step", step)
        case "session" if not writing:
            return _object(record, "session", session)
        case "extension":
            return _object(record, "extension", extension)
        case _:
            return record


def _staged_media(data: _Object, visit: Callable[[_Object], _Object], *, writing: bool) -> _Object:
    # Only the prepared source owns bytes, never its transform history.
    def attachment(item: _Object) -> _Object:
        source = item.get("source")
        retention = item.get("retention")
        if retention not in ("blob", "inline") and not (
            isinstance(source, dict) and "uri" in source
        ):
            return item  # Historical observations and remote links have no payload.
        _check_version(data.get("version"))
        _check_version(data.get("media_version"))
        if (
            not isinstance(source, dict)
            or source.keys() - {"filename"} != {"media_type", "digest", "size_bytes", "uri"}
            or ("filename" in source and not isinstance(source["filename"], str))
            or not isinstance(uri := source.get("uri"), str)
            or item.get("origin") != "attach_media"
            or "type" in item
            or "extensions" in item
            or not all(type(item.get(k)) is int and item[k] >= 0 for k in ("index", "ordinal"))
            or not all(
                isinstance(item.get(k), str) and item[k].strip()
                for k in ("action_id", "occurrence_id")
            )
            or item.get("source_kind") != "inline"
            or item.get("mime_type") != source.get("media_type")
            or item.get("sha256") != _hex_digest(source.get("digest"))
            or _size(item.get("size_bytes")) != _size(source.get("size_bytes"))
        ):
            raise ValueError("Invalid staged ATIF media reference")
        inline = uri[:5].lower() == "data:"
        if (inline and not writing) or retention != ("inline" if inline else "blob"):
            raise ValueError("Invalid staged ATIF media retention")
        # Reuse native source validation and budgets without adding native
        # part extensions to the flat tool_media observation.
        updated = visit({"source": source})
        if not inline:
            return item
        return {**item, "source": updated["source"], "retention": "blob"}

    if not isinstance(data.get("media", []), list):
        raise ValueError("ATIF staged media must be an array")
    return _array(data, "media", attachment)


def _provenance(owner: _Object) -> _Object:
    extensions = owner.get("extensions", {})
    if not isinstance(extensions, dict) or not isinstance(extensions.get(_NAMESPACE, {}), dict):
        raise ValueError("Invalid fast-agent ATIF media extensions")
    return extensions.get(_NAMESPACE, {})


def _check_version(version: object) -> None:
    if type(version) is not int or version != 1:
        raise ValueError("Unsupported fast-agent ATIF media version")


def _hex_digest(value: object) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError("Invalid ATIF media digest")
    return value.removeprefix(_DIGEST_PREFIX)


def _size(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Invalid ATIF media size")
    return value


def _uri(digest: str) -> str:
    return f"blobs/sha256/{digest[:2]}/{digest}"


def _decode(uri: str, mime: str) -> Iterator[bytes]:
    prefix = f"data:{mime};base64,"
    if uri[: len(prefix)].lower() != prefix.lower():
        raise ValueError("Invalid ATIF media data URI or mismatched media type")
    for start in range(len(prefix), len(uri), _CHUNK):
        encoded = uri[start : start + _CHUNK]
        try:
            block = base64.b64decode(encoded, validate=True)
        except ValueError:
            raise ValueError("Invalid ATIF media base64") from None
        # Check canonical padding (and pad bits), including at chunk boundaries.
        if ("=" in encoded and start + _CHUNK < len(uri)) or base64.b64encode(
            block
        ).decode() != encoded:
            raise ValueError("Invalid ATIF media base64")
        yield block


def _at(path: Path, parent: int | None) -> Path | str:
    return path if parent is None else path.name


def _reparse(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


@contextmanager
def _directory(
    path: Path, parent: int | None = None, *, create: bool = False, private: bool = False
) -> Generator[int | None, None, None]:
    name = _at(path, parent)
    if create:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
    info = os.lstat(name, dir_fd=parent)
    if not stat.S_ISDIR(info.st_mode) or _reparse(info):
        raise ValueError("ATIF blob directory must not be a link")
    # Anchor each operation below the caller's root on platforms with dir_fd.
    # Otherwise use checked paths (including rejection of Windows junctions).
    if os.open not in os.supports_dir_fd:
        yield None
        return
    fd = os.open(name, _READ_FLAGS | os.O_DIRECTORY, dir_fd=parent)
    try:
        opened = os.fstat(fd)
        if not os.path.samestat(info, opened):
            raise ValueError("ATIF blob directory changed during access")
        if (
            (create or private)
            and os.name == "posix"
            and (opened.st_uid != os.geteuid() or opened.st_mode & 0o077)
        ):
            raise ValueError("ATIF blob directory must be private to this user")
        yield fd
    finally:
        os.close(fd)


def _check_regular(info: os.stat_result, size: int, *, private: bool) -> None:
    if not stat.S_ISREG(info.st_mode) or _reparse(info) or info.st_nlink != 1:
        raise ValueError("ATIF blob must be a regular file without links")
    if info.st_size != size:
        raise ValueError("ATIF blob size mismatch")
    if private and os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise ValueError("ATIF blob must be private to this user")


def _verify_blob(path: Path, parent: int | None, digest: str, size: int, *, private: bool) -> None:
    name = _at(path, parent)
    info = os.lstat(name, dir_fd=parent)
    _check_regular(info, size, private=private)
    fd = os.open(name, _READ_FLAGS | getattr(os, "O_NONBLOCK", 0), dir_fd=parent)
    with os.fdopen(fd, "rb", buffering=0) as stream:
        opened = os.fstat(fd)
        _check_regular(opened, size, private=private)
        if not os.path.samestat(info, opened):
            raise ValueError("ATIF blob changed during access")
        hash_ = hashlib.sha256()
        remaining = size
        while remaining:
            block = stream.read(min(_CHUNK, remaining))
            if not block:
                raise ValueError("ATIF blob size mismatch")
            hash_.update(block)
            remaining -= len(block)
        if stream.read(1):
            raise ValueError("ATIF blob size mismatch")
        final = os.lstat(name, dir_fd=parent)
        _check_regular(final, size, private=private)
        if (
            not os.path.samestat(opened, final)
            or opened.st_mtime_ns != final.st_mtime_ns
            or opened.st_ctime_ns != final.st_ctime_ns
        ):
            raise ValueError("ATIF blob changed during access")
        if hash_.hexdigest() != digest:
            raise ValueError("ATIF blob digest mismatch")


@contextmanager
def _publishing_lock(directory: int | None, *, exclusive: bool) -> Generator[None, None, None]:
    # Cooperating POSIX readers must not see link()'s transient second name.
    # Use the existing shard directory, leaving no lockfiles to clean up.
    if os.name != "posix":
        yield  # Windows rename() does not overwrite and creates no second link.
        return
    assert directory is not None
    fcntl.flock(directory, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    try:
        yield
    finally:
        fcntl.flock(directory, fcntl.LOCK_UN)


class _Budget:
    def __init__(self) -> None:
        self._sizes: dict[str, int] = {}
        self._total = 0

    def check(self, digest: str, size: int) -> None:
        if size > _MAX_FILE_BYTES:
            raise ValueError("ATIF media exceeds the per-file byte limit")
        known = self._sizes.get(digest)
        if known is not None:
            if size != known:
                raise ValueError("ATIF media size mismatch")
        elif self._total + size > _MAX_TRACE_BYTES:
            raise ValueError("ATIF media exceeds the distinct-byte limit")

    def add(self, digest: str, size: int) -> None:
        if digest not in self._sizes:
            self._sizes[digest] = size
            self._total += size

    def blob_uris(self) -> tuple[str, ...]:
        return tuple(_uri(digest) for digest in self._sizes)


class MediaStore:
    """Store media relative to a trace's parent; never follow arbitrary URIs.

    Use one instance per journal and serialize calls within that journal. Other
    writers in the same parent may independently share the immutable blobs.
    """

    def __init__(self, root: Path) -> None:
        self._root = root.absolute()
        self._blobs = self._root / "blobs"
        self._sha256 = self._blobs / "sha256"
        self._captured = _Budget()
        self._verified = _Budget()

    def externalize(self, record: _Object) -> _Object:
        """Publish inline media before journaling it, copying only modified branches."""
        return _walk(record, self._externalize_part, writing=True)

    def verify(self, record: _Object) -> None:
        """Verify one raw record, with separate accounting from capture."""
        _walk(record, self._verify_part, writing=False)

    def verified_blob_uris(self) -> tuple[str, ...]:
        """Relative URIs of blob dependencies seen by successful verification."""
        return self._verified.blob_uris()

    def _externalize_part(self, part: _Object) -> _Object:
        return self._part(part, writing=True)

    def _verify_part(self, part: _Object) -> _Object:
        return self._part(part, writing=False)

    def _part(self, part: _Object, *, writing: bool) -> _Object:
        source = part.get("source")
        if source is None and part.get("type") not in _MEDIA_PARTS:
            return part
        if not isinstance(source, dict) or part.get("type") not in (None, *_MEDIA_PARTS):
            raise ValueError("Invalid ATIF media part")
        mime = source.get("media_type")
        if not isinstance(mime, str) or not _MEDIA_TYPE.fullmatch(mime):
            raise ValueError("Invalid ATIF media type")
        digest = _hex_digest(source["digest"]) if "digest" in source else None
        size = _size(source["size_bytes"]) if "size_bytes" in source else None
        provenance = _provenance(part)
        if "media_version" in provenance:
            _check_version(provenance["media_version"])
        retention = provenance.get("retention")
        if "uri" not in source:
            if digest is None:
                raise ValueError("ATIF media source requires a digest or URI")
            if retention not in (None, "digest_only"):
                raise ValueError("ATIF media retention does not match digest-only source")
            return part  # Digest-only ATIF input carries no file dependency.

        uri = source["uri"]
        if not isinstance(uri, str):
            raise ValueError("Invalid ATIF media URI")
        if writing and uri[:5].lower() == "data:":
            prefix_length = len(f"data:{mime};base64,")
            if len(uri) - prefix_length > ((_MAX_FILE_BYTES + 2) // 3) * 4:
                raise ValueError("ATIF media exceeds the per-file byte limit")
            digest, size = self._store(_decode(uri, mime), digest, size)
            return {
                **part,
                "source": {
                    **source,
                    "digest": _DIGEST_PREFIX + digest,
                    "size_bytes": size,
                    "uri": _uri(digest),
                },
                "extensions": {
                    **part.get("extensions", {}),
                    _NAMESPACE: {
                        "version": 1,
                        **provenance,
                        "media_version": 1,
                        "retention": "blob",
                    },
                },
            }
        if digest is None or size is None or uri != _uri(digest):
            raise ValueError("ATIF media URI must be canonical and match its digest and size")
        if retention not in (None, "blob"):
            raise ValueError("ATIF media retention does not match its blob source")
        budget = self._captured if writing else self._verified
        budget.check(digest, size)
        shard = self._sha256 / digest[:2]
        with (
            _directory(self._root) as root,
            _directory(self._blobs, root, private=writing) as blobs,
            _directory(self._sha256, blobs, private=writing) as sha256,
            _directory(shard, sha256, private=writing) as directory,
            _publishing_lock(directory, exclusive=False),
        ):
            _verify_blob(shard / digest, directory, digest, size, private=writing)
        budget.add(digest, size)
        return part

    def _store(
        self, blocks: Iterator[bytes], expected_digest: str | None, expected_size: int | None
    ) -> tuple[str, int]:
        if expected_size is not None:
            if expected_size > _MAX_FILE_BYTES:
                raise ValueError("ATIF media exceeds the per-file byte limit")
            if expected_digest is not None:
                self._captured.check(expected_digest, expected_size)
        with _directory(self._root) as root, _directory(self._blobs, root, create=True) as blobs:
            stage = self._blobs / f".stage-{uuid4().hex}"
            name = _at(stage, blobs)
            fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                0o600,
                dir_fd=blobs,
            )
            try:
                size = 0
                hash_ = hashlib.sha256()
                with os.fdopen(fd, "wb") as stream:
                    for block in blocks:
                        size += len(block)
                        if size > _MAX_FILE_BYTES:
                            raise ValueError("ATIF media exceeds the per-file byte limit")
                        if expected_size is not None and size > expected_size:
                            raise ValueError("ATIF media size mismatch")
                        hash_.update(block)
                        stream.write(block)
                digest = hash_.hexdigest()
                if expected_size is not None and size != expected_size:
                    raise ValueError("ATIF media size mismatch")
                if expected_digest is not None and digest != expected_digest:
                    raise ValueError("ATIF media digest mismatch")
                self._captured.check(digest, size)
                self._publish(stage, blobs, digest, size)
            finally:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=blobs)
        self._captured.add(digest, size)
        return digest, size

    def _publish(self, stage: Path, blobs: int | None, digest: str, size: int) -> None:
        shard = self._sha256 / digest[:2]
        target = shard / digest
        with (
            _directory(self._sha256, blobs, create=True) as sha256,
            _directory(shard, sha256, create=True) as directory,
            _publishing_lock(directory, exclusive=True),
        ):
            try:
                if os.name == "nt":
                    os.rename(stage, target)
                else:
                    os.link(
                        _at(stage, blobs),
                        _at(target, directory),
                        src_dir_fd=blobs,
                        dst_dir_fd=directory,
                    )
                    # An interruption before unlink leaves two names. Future
                    # writers reject that inode rather than guessing at recovery.
                    os.unlink(_at(stage, blobs), dir_fd=blobs)
            except FileExistsError:
                # Never overwrite a preexisting entry, even if it is corrupt.
                _verify_blob(target, directory, digest, size, private=True)
