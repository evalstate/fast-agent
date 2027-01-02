"""Private local storage and guarded inspection of one immutable prefix.

The application home is trusted. Session contents are not. Open components
below the private namespace relative to directory descriptors, never through
a symlink. J1 requires POSIX hard links and directory fsync.
"""

from __future__ import annotations

import errno
import os
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fast_agent.session.local_key import checkpoint_key

from . import wire
from .projection import Conflict, Projection

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from pathlib import Path

    from . import checkpoint
    from .records import Ref


class CorruptJournal(ValueError):
    """The published state could not be verified. No partial restore."""


@contextmanager
def _verify(description: str) -> Generator[None]:
    """Distinguish an invalid graph from a transient inability to read it."""
    try:
        yield
    except CorruptJournal:
        raise
    except (
        ValueError,
        RecursionError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
        PermissionError,
    ) as exc:
        raise CorruptJournal(description) from exc
    except OSError as exc:
        if exc.errno != errno.ELOOP:
            raise
        raise CorruptJournal(description) from exc


def _private(info: os.stat_result) -> None:
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("journal requires a private path owned by this user")


@contextmanager
def directory(path: Path | str, *, parent: int | None = None) -> Generator[int]:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        _private(os.fstat(fd))
        yield fd
    finally:
        os.close(fd)


def location(home: Path, session_id: str, *, create: bool = False) -> Path:
    if os.name != "posix":
        raise NotImplementedError("session journal requires local POSIX storage")
    # The full CLI also creates named imports. Dedicated journal reads still
    # require exact UUIDs, never application names or selectors.
    sid = (wire.SESSION_ID if create else wire.FILE_ID).validate_python(session_id, strict=True)
    base = home.resolve(strict=True) / "sessions-v9"
    if create:
        base.mkdir(mode=0o700, exist_ok=True)
        parent = os.open(base.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    with directory(base) as parent:
        if not create:
            with directory(sid, parent=parent):
                pass  # a missing session is different from a missing file inside it
        return base / sid


def read_file(parent: int, name: str, maximum: int, expected: Ref | None = None) -> bytes:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        info = os.fstat(fd)
        _private(info)
        if not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
            raise ValueError("invalid journal file type or length")
        if expected is not None and info.st_size != expected.size:
            raise ValueError("journal length mismatch")
        data = os.read(fd, info.st_size + 1)
        if len(data) != info.st_size or (expected is not None and not expected.matches(data)):
            raise ValueError("journal object or segment digest mismatch")
        return data
    finally:
        os.close(fd)


def read_manifest(folder: int, session_id: str) -> wire.Manifest:
    with _verify("cannot verify journal manifest"):
        return wire.Manifest.decode(
            read_file(folder, "session.json", wire.MAX_MANIFEST), session_id
        )


def read_object(objects: int, ref: Ref) -> bytes:
    return read_file(objects, ref.digest, wire.MAX_OBJECT, ref)


@dataclass(frozen=True, slots=True)
class Snapshot:
    path: Path
    manifest: wire.Manifest
    view: Projection
    reachable: frozenset[Ref]
    retained: int
    chain: tuple[wire.Tip, ...]
    # A scheduling hint, not part of the committed state.
    cached_sequence: int = field(default=0, compare=False, repr=False)

    @contextmanager
    def reader(self) -> Generator[Callable[[Ref], bytes]]:
        """Allow appends, but never use a snapshot invalidated by reclamation."""
        from . import retention

        with ExitStack() as stack:
            with _verify("cannot verify pinned journal"):
                stack.enter_context(retention.reading(self.path))
                folder = stack.enter_context(directory(self.path))
                current = read_manifest(folder, self.path.name)
                objects = stack.enter_context(directory("objects", parent=folder))
            if (
                current.instance != self.manifest.instance
                or current.baseline != self.manifest.baseline
            ):
                raise Conflict("journal history changed; refresh the pinned view")

            def read(ref: Ref) -> bytes:
                if ref not in self.reachable:
                    raise ValueError("object is not in this prefix")
                with _verify("cannot verify referenced object"):
                    return read_object(objects, ref)

            yield read

    def read(self, ref: Ref) -> bytes:
        with self.reader() as read:
            return read(ref)


def _cached_prefix(folder: int, manifest: wire.Manifest, key: bytes) -> checkpoint.Prefix | None:
    from . import checkpoint

    if manifest.depth < checkpoint.MIN_COMMITS:
        return None
    try:
        data = read_file(folder, checkpoint.NAME, checkpoint.MAX_BYTES)
        return checkpoint.decode(data, manifest, key=key)
    except (OSError, ValueError, RuntimeError, IndexError):
        # This boundary covers the optional file and local key ONLY. A failed
        # read of a real segment or object is never a checkpoint miss.
        return None


def recover(path: Path, *, use_checkpoint: bool = True) -> Snapshot:
    """Verify one manifest under an existing guard or lease."""
    with _verify(f"cannot verify session {path.name}"), directory(path) as folder:
        return _load(path, folder, read_manifest(folder, path.name), use_checkpoint=use_checkpoint)


def _load(path: Path, folder: int, manifest: wire.Manifest, *, use_checkpoint: bool) -> Snapshot:
    """Verify a pinned prefix, retaining tips but never buffering its event payloads."""
    from . import baseline, checkpoint, packing

    with (
        directory("journal", parent=folder) as segments,
        directory("objects", parent=folder) as objects,
    ):
        cut = manifest.baseline
        reader = packing.Reader(segments, manifest)
        key = None
        if use_checkpoint and manifest.depth >= min(
            checkpoint.MIN_COMMITS, checkpoint.PAGE_COMMITS
        ):
            try:
                key = checkpoint_key("journal", create=False)
            except (OSError, ValueError, RuntimeError):
                pass  # caches never affect the authority or availability of the journal
        prefix = _cached_prefix(folder, manifest, key) if key is not None else None
        anchor = prefix.chain[-1] if prefix is not None else None
        suffix: list[wire.Tip] = []
        tip = manifest.tip
        while tip is not None and tip != anchor:
            depth = tip.sequence - manifest.offset
            if key is not None and depth % checkpoint.PAGE_COMMITS == 0:
                page = checkpoint.read_page(segments, manifest, tip, key)
                # An older projection cache can end *inside* an index page.
                if page is not None and (
                    anchor is None
                    or (page.prior is not None and page.prior.sequence >= anchor.sequence)
                ):
                    suffix.extend(reversed(page.tips))
                    tip = page.prior
                    continue
            suffix.append(tip)
            if cut is not None and tip.sequence == cut.sequence:
                tip = None
            else:
                tip = wire.previous(manifest, tip, reader.segment(tip))

        prefix = prefix if tip is not None else None
        chain = (prefix.chain if prefix is not None else ()) + tuple(reversed(suffix))
        if len(chain) != manifest.depth:
            raise ValueError("invalid retained journal depth")

        image = b""
        if cut is not None:
            with directory("baselines", parent=folder) as baselines:
                image = read_file(baselines, cut.ref.digest, baseline.MAX_IMAGE_BYTES, cut.ref)

        retained = len(image)
        reachable: dict[str, Ref] = {}

        def verify(refs: Iterable[Ref]) -> None:
            nonlocal retained
            for ref in refs:
                known = reachable.get(ref.digest)
                if known is not None:
                    if known.size != ref.size:
                        raise ValueError("journal length mismatch")
                    continue
                read_object(objects, ref)
                retained += ref.size
                reachable[ref.digest] = ref

        # Verify every reachable byte even on a cache hit. An index is never a
        # replacement for a segment, object, or the authoritative cut.
        view = prefix.view if prefix is not None else Projection(manifest.instance)
        if prefix is not None:
            verify(prefix.objects)
        for index, (item, data) in enumerate(zip(chain, reader.forward(chain), strict=True)):
            retained += item.segment.size
            if prefix is not None and index < len(prefix.chain):
                continue
            if cut is not None and item.sequence == cut.sequence:
                prior = wire.decode_cut(manifest, item, data)
                view = baseline.decode(image, manifest, item, prior)
                image = b""
                verify(view.live_references())
                continue
            prior, batch, fingerprint = wire.decode(manifest, item, data)
            if prior != (chain[index - 1] if index else None):
                raise ValueError("journal predecessor mismatch")
            verify(batch.references())
            view = view.extend_verified(((batch, fingerprint),))
        if view.profile != manifest.profile or view.sequence != (
            manifest.tip.sequence if manifest.tip is not None else 0
        ):
            raise ValueError("journal projection does not match manifest")
        return Snapshot(
            path,
            manifest,
            view,
            frozenset(reachable.values()),
            retained,
            chain,
            anchor.sequence if prefix is not None and anchor is not None else 0,
        )


@dataclass(frozen=True, slots=True)
class SessionIndex:
    """Cheap listing; existence of a manifest is not evidence of a restorable graph."""

    sessions: tuple[wire.Manifest, ...]
    unreadable: tuple[str, ...]


def list_sessions(home: Path) -> SessionIndex:
    """List published sessions, newest first, without leases, replay or object I/O."""
    base = home / "sessions-v9"
    if not base.exists():
        return SessionIndex((), ())
    found = []
    unreadable = []
    with directory(base) as parent:
        for name in os.listdir(parent):
            try:
                wire.FILE_ID.validate_python(name, strict=True)
            except ValueError:
                continue  # locks and staging directories do not have session IDs
            try:
                with directory(name, parent=parent) as folder:
                    manifest = read_manifest(folder, name)
            except (ValueError, OSError):
                unreadable.append(name)
            else:
                if manifest.tip is not None:
                    found.append(manifest)
    found.sort(key=lambda m: (m.updated, m.session_id), reverse=True)
    return SessionIndex(tuple(found), tuple(sorted(unreadable)))


def read_session(home: Path, session_id: str) -> Snapshot:
    """Inspect the published tip without acquiring ownership or writing files."""
    from . import retention

    path = location(home, session_id)
    with retention.reading(path):
        return recover(path)
