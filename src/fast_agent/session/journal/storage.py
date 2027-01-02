"""One leased FIFO for a session.

Create/open are synchronous acquisition boundaries. Expensive commit work runs
on the lease's single worker; cancelling an await does not cancel acceptance,
acknowledgement or release. There is no second writer for independent edits.
"""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Timer
from typing import TYPE_CHECKING
from uuid import uuid4

from fast_agent.session.atomic_io import atomic_stage_bytes, atomic_write_bytes
from fast_agent.session.locking import SessionClosedError, SessionLockStore

from . import _files, checkpoint, local, packing, retention, wire
from .local import CorruptJournal as CorruptJournal
from .local import Snapshot, directory
from .local import read_session as read_session
from .pressure import RECOVERY_HINT, DiskWarning, is_disk_pressure
from .projection import Conflict, Projection
from .records import Batch, Ref, Revised

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from fast_agent.session.locking import SessionOwnerLease


_IDLE_SECONDS = 2.0


class Stopped(RuntimeError):
    """This lease cannot publish more work. Retrying the same batch will not help."""


class Paused(RuntimeError):
    """Retry the failed prerequisite with the original operation and content."""


class Uncertain(Paused):
    """A manifest replace was attempted but durability has not been confirmed."""


@dataclass(frozen=True, slots=True)
class _Request:
    batch: Batch
    objects: tuple[bytes, ...]
    optional: bool


def _staging(path: Path) -> TemporaryDirectory[str]:
    return TemporaryDirectory(dir=path.parent, prefix=".stage-", ignore_cleanup_errors=True)


def _stage(staging: Path, data: bytes) -> Path:
    path = atomic_stage_bytes(staging, "journal", data)
    assert path is not None  # no cancellation token
    return path


def _stage_commit(staging: Path, payloads: list[bytes]) -> list[Path]:
    """Overlap independent file syncs, never publication or acknowledgement.

    Each _stage owns a private file. Limit both outstanding work and open
    descriptors even for large imports. The pool joins before cleanup on every
    error path, so no writer can recreate the staging tree after a failed save.
    """
    files: list[Path] = []
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="journal-stage") as pool:
        for group in batched(payloads, 4):
            jobs = []
            for data in group:
                try:
                    jobs.append(pool.submit(_stage, staging, data))
                except RuntimeError:
                    # The interpreter can stop accepting executor submissions
                    # before the journal worker drains its accepted commits.
                    break
            files.extend(job.result() for job in jobs)
            if len(jobs) != len(group):
                break
    # Only submission refusal falls back. Never retry an actual staging error.
    files.extend(_stage(staging, data) for data in payloads[len(files) :])
    return files


def _publish_windows(staged: Path, path: Path, *, reserved: bool) -> None:
    # Readers or scanners can temporarily deny delete sharing. The owner
    # and checkpoint locks fence competing writers across both operations.
    import time

    def attempt(operation: Callable[[], object]) -> None:
        for delay in (0.005, 0.015, 0.045):
            try:
                operation()
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32):
                    raise
                time.sleep(delay)
        operation()

    if reserved:
        with directory(path):
            pass
        attempt(path.rmdir)
    try:
        attempt(lambda: staged.rename(path))
    except OSError:
        if reserved and not path.exists(follow_symlinks=False):
            path.mkdir(mode=0o700)
        raise


def _create(path: Path, manifest: wire.Manifest, *, reserved: bool) -> None:
    # Never expose a half-initialized session under an addressable ID.
    with _staging(path) as tmp:
        staged = Path(tmp) / "new"
        staged.mkdir(mode=0o700)
        for name in ("journal", "objects"):
            (staged / name).mkdir(mode=0o700)
        atomic_write_bytes(staged / "session.json", manifest.encoded())
        with directory(staged) as folder:
            _files.sync(folder)
        if sys.platform == "win32":
            _publish_windows(staged, path, reserved=reserved)
        else:
            staged.rename(path)
        with directory(path.parent) as parent:
            _files.sync(parent)


def _republish(snapshot: Snapshot) -> None:
    # A successful second fsync alone need not redo a failed metadata write.
    # Replace *identical verified* bytes, without allocating another operation.
    with (
        directory(snapshot.path) as folder,
        _staging(snapshot.path) as tmp,
    ):
        pointer = _stage(Path(tmp), snapshot.manifest.encoded())
        _files.replace(pointer, "session.json", dst_dir_fd=folder)
        _files.sync(folder)


async def _wait[T](future: Future[T]) -> T:
    wrapped = asyncio.wrap_future(future)
    try:
        return await asyncio.shield(wrapped)
    except asyncio.CancelledError:
        wrapped.add_done_callback(lambda done: done.exception())
        raise


class Journal:
    def __init__(
        self,
        snapshot: Snapshot,
        locks: SessionLockStore,
        lease: SessionOwnerLease,
        *,
        borrowed: bool = False,
    ) -> None:
        self._snapshot = snapshot
        self._borrowed = borrowed
        self._disk_warning = DiskWarning()
        self._first = snapshot.view.sequence
        self._idle_timer: Timer | None = None
        self._interrupt_cache = Event()
        self._idle_attempt = max(snapshot.cached_sequence, snapshot.manifest.offset)
        self._idle_saved = 0
        self._locks = locks
        self._lease = lease
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session-journal")
        self._admission = Lock()
        self._abort = Event()
        self._closing: Future[None] | None = None
        # The executor orders work. Keep failed prerequisites and any followers
        # already admitted before failure, including detached callers' bytes.
        self._pending: deque[_Request] = deque()
        self._noops: dict[str, tuple[bytes, int]] = {}
        self._stopped: str | None = None
        self._unobserved = Event()
        self._uncertain: Snapshot | None = None

    @property
    def session_id(self) -> str:
        return self._lease.session_id

    @property
    def owner_token(self) -> str:
        return self._lease.owner.token

    @property
    def snapshot(self) -> Snapshot:
        """Pin the last acknowledged view and objects under this lease."""
        return self._snapshot

    @property
    def view(self) -> Projection:
        """Last acknowledged prefix. Never optimistically advanced by a waiter."""
        return self._snapshot.view

    @classmethod
    def create(cls, home: Path, *, packed: bool = False) -> Journal:
        return cls._create_new(home, wire.Manifest.empty(uuid4().hex, packed=packed))

    @classmethod
    def _create_new(cls, home: Path, manifest: wire.Manifest) -> Journal:
        # Import and fork need the destination identity for preflight and seals.
        return cls._acquire(
            local.location(home, manifest.session_id, create=True),
            new=manifest,
        )

    @classmethod
    def open(cls, home: Path, session_id: str) -> Journal:
        return cls._acquire(local.location(home, session_id))

    @classmethod
    def _acquire(cls, path: Path, *, new: wire.Manifest | None = None) -> Journal:
        base = path.parent
        if sys.platform == "win32":
            from . import _windows

            _windows.prepare(base.parent, create=False, writable=True)
        (base / ".locks").mkdir(mode=0o700, exist_ok=True)
        with directory(base / ".locks"):
            locks = SessionLockStore(base)
        lease = locks.acquire_owner(
            path,
            started_at=datetime.now(UTC).isoformat(),
            surface="journal",
            token=uuid4().hex,
            timeout=0,
        )
        try:
            return cls.attach(path, locks, lease, new=new, borrowed=False)
        except BaseException:
            lease.release()
            raise

    @classmethod
    def attach(
        cls,
        path: Path,
        locks: SessionLockStore,
        lease: SessionOwnerLease,
        *,
        new: wire.Manifest | None = None,
        borrowed: bool = True,
    ) -> Journal:
        """Use the manager's existing owner, including for nested child sessions."""
        with locks.checkpoint(path):
            if new is not None:
                # Managers reserve an empty directory under their own lease.
                # A standalone named import must not replace even an empty one.
                if not borrowed and path.exists(follow_symlinks=False):
                    raise FileExistsError(path)
                _create(path, new, reserved=borrowed)
            retention.prepare(path)
            snapshot = local.recover(path)
            if new is None:
                _republish(snapshot)
        return cls(snapshot, locks, lease, borrowed=borrowed)

    async def __aenter__(self) -> Journal:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            await self.aclose()
        except (Paused, Stopped) as failure:
            if exc is None:
                raise
            exc.add_note(f"Journal close: {failure}")

    async def aclose(self, *, abort: bool = False) -> None:
        """Stop admission, drain or fence out unpublished work, then unlock."""
        await _wait(self._finish(abort))

    def close_sync(self, *, abort: bool = False, checkpoint_on_abort: bool = False) -> None:
        self._finish(abort, checkpoint_on_abort=checkpoint_on_abort).result()

    def _finish(self, abort: bool, *, checkpoint_on_abort: bool = False) -> Future[None]:
        with self._admission:
            if abort:
                self._abort.set()
            if self._closing is None:
                if self._idle_timer is not None:
                    self._interrupt_cache.set()
                    self._idle_timer.cancel()
                    self._idle_timer = None
                self._closing = self._worker.submit(self._release, checkpoint_on_abort)
                self._worker.shutdown(wait=False)
            return self._closing

    def _release(self, checkpoint_on_abort: bool) -> None:
        try:
            if self._abort.is_set():
                if checkpoint_on_abort:
                    self._cache_if_due(on_abort=True)
                return
            # Drain each retained write at most once. A persistent failure ends
            # the lease explicitly; never tell a closed handle to retry().
            while self._pending:
                try:
                    self._execute(None)
                except Exception as exc:
                    if self._abort.is_set():
                        return
                    error = Uncertain if self._uncertain is not None else Stopped
                    raise error(
                        f"closed with unresolved work ({len(self._pending)} pending)"
                    ) from exc
            self._check_alive()
            self._cache_if_due()
        finally:
            if not self._borrowed:
                self._lease.release()

    def _schedule_cache(self) -> None:
        """On the FIFO, arm at most one wakeup per lease. Never sleep on the worker."""
        sequence = self.view.sequence
        if sequence - self._idle_attempt < checkpoint.MIN_COMMITS:
            return
        with self._admission:
            if self._closing is not None or self._idle_timer is not None:
                return
            self._interrupt_cache.clear()
            timer = Timer(_IDLE_SECONDS, self._prepare_idle, args=(sequence,))
            timer.daemon = True
            try:
                timer.start()
            except RuntimeError:  # Thread exhaustion or interpreter shutdown.
                self._idle_attempt = sequence
                return
            self._idle_timer = timer

    def _prepare_idle(self, sequence: int) -> None:
        # Compute on the timer thread, never on the commit queue. This may
        # race a commit or release: use one immutable snapshot and no I/O.
        snapshot = self._snapshot
        body = None
        if snapshot.view.sequence == sequence and not self._interrupt_cache.is_set():
            try:
                body = checkpoint.encode_body(snapshot, self._interrupt_cache)
            except (OSError, ValueError, RuntimeError):
                pass
        with self._admission:
            if self._closing is None:
                try:
                    self._worker.submit(self._refresh_idle, sequence, body)
                except RuntimeError:
                    pass  # Interpreter shutdown.

    def _refresh_idle(self, sequence: int, body: bytes | None) -> None:
        # Only the FIFO can seal a prepared image. Release is either already
        # scheduled (drop the result), or must queue behind this refresh.
        with self._admission:
            self._idle_timer = None
            if self._closing is not None:
                return
        if not self._can_cache(on_abort=False):
            return  # A successful retry can re-arm the refresh.
        if sequence != self.view.sequence or self._interrupt_cache.is_set():
            self._schedule_cache()  # Even a no-op can interrupt preparation.
            return
        self._idle_attempt = sequence
        if body is not None and self._publish_cache(
            checkpoint.NAME, lambda _: checkpoint.seal(body), False
        ):
            self._idle_saved = sequence

    def _can_cache(self, *, on_abort: bool) -> bool:
        return not (
            self._pending
            or self._uncertain is not None
            or self._stopped is not None
            or (self._abort.is_set() and not on_abort)
            or self._unobserved.is_set()
        )

    def _cache_if_due(self, *, on_abort: bool = False) -> None:
        if not self._can_cache(on_abort=on_abort):
            return
        snapshot = self._snapshot
        # Discovery only considers unowned sessions. Don't publish this extra
        # index during a live refresh, or for journals without a host profile.
        if snapshot.view.profile is not None and snapshot.view.agents:
            self._publish_cache(checkpoint.ACTIVE, checkpoint.encode_active, on_abort)

        # Preserve the close threshold across leases. If we were already due
        # at release, seal any short tail after the last idle refresh as well.
        last = max(snapshot.cached_sequence, snapshot.manifest.offset)
        if snapshot.view.sequence - last < checkpoint.MIN_COMMITS:
            return
        if snapshot.view.sequence != self._idle_saved:
            self._publish_cache(checkpoint.NAME, checkpoint.encode, on_abort)

    def _publish_cache(
        self, name: str, encode: Callable[[Snapshot], bytes | None], on_abort: bool
    ) -> bool:
        # This is not a commit: failure cannot change acknowledgement or close.
        snapshot = self._snapshot
        try:
            data = encode(snapshot)
            if data is None:
                return False
            with _staging(snapshot.path) as tmp:
                staged = _stage(Path(tmp), data)
                with (
                    self._locks.checkpoint(snapshot.path, timeout=0),
                    directory(snapshot.path) as folder,
                ):
                    if local.read_manifest(folder, self.session_id) == snapshot.manifest and (
                        on_abort or not self._abort.is_set()
                    ):
                        _files.replace(staged, name, dst_dir_fd=folder)
                        return True
        except (OSError, ValueError, RuntimeError):
            pass
        return False

    def check_dispatch(self) -> None:
        """Don't start new external effects after a known failed prerequisite."""
        with self._admission:
            self._check_alive()
            # A normal in-flight replace also has a prepared, uncertain tip.
            # Only a failed request on the queue fences other dispatches.
            if self._pending:
                self._raise_if_blocked()

    def _raise_if_blocked(self) -> None:
        if self._stopped is not None:
            raise Stopped(self._stopped)
        if self._uncertain is not None:
            raise Uncertain("unacknowledged publication; retry the original operation")
        if self._pending:
            raise Paused("earlier work remains pending; call retry() before new operations")

    async def commit(
        self, batch: Batch, objects: tuple[bytes, ...] = (), *, optional: bool = False
    ) -> int:
        """Return the committed sequence, or the current sequence for a no-op."""
        return await self._submit(self._request(batch, objects, optional))

    def commit_sync(
        self,
        batch: Batch,
        objects: tuple[bytes, ...] = (),
    ) -> int:
        """Synchronous callers use the very same ordered worker and commit fence."""
        request = self._request(batch, objects, False)
        return self._enqueue(request).result()

    @staticmethod
    def _request(
        batch: Batch,
        objects: tuple[bytes, ...],
        optional: bool,
    ) -> _Request:
        if not isinstance(batch, Batch):
            raise TypeError("commit requires a Batch")
        objects = tuple(objects)
        if any(not isinstance(data, bytes) for data in objects):
            raise TypeError("commit requires immutable bytes")
        if optional and not (
            len(batch.events) == 1
            and isinstance(batch.events[0], Revised)
            and batch.events[0].cause == "checkpoint"
            and not batch.events[0].deliveries
            and not batch.events[0].pending
            and not batch.events[0].receipts
        ):
            raise ValueError("only a standalone progress checkpoint may be optional")
        return _Request(batch, objects, optional)

    def retry_pending_sync(self) -> bool:
        """Drain failed prerequisites before a manager's clean-close metadata patch.

        The manager serializes synchronous submissions under its commit fence.
        Replay the immutable request, including a possibly visible manifest,
        never the model, tool or metadata callback that produced it.
        """
        with self._admission:
            pending = len(self._pending)
        for _ in range(pending):
            self._enqueue(None).result()
        return bool(pending)

    async def retry(self) -> int:
        """Retry exactly the oldest unresolved request, including its original bytes."""
        return await self._submit(None)

    def _enqueue(self, request: _Request | None) -> Future[int]:
        with self._admission:
            if self._closing is not None:
                raise SessionClosedError(self.session_id)
            if self._pending and request and request.batch != self._pending[0].batch:
                self._raise_if_blocked()
            if self._idle_timer is not None:
                # Supersede CPU work promptly, even before this commit runs.
                self._interrupt_cache.set()
            return self._worker.submit(self._execute, request)

    async def _submit(self, request: _Request | None) -> int:
        job = self._enqueue(request)
        try:
            return await _wait(job)
        except asyncio.CancelledError:
            if request is None or not request.optional:
                job.add_done_callback(self._on_detach)
            raise

    def _on_detach(self, job: Future[int]) -> None:
        if isinstance(job.exception(), Conflict):
            self._unobserved.set()

    def _check_alive(self) -> None:
        if self._abort.is_set():
            raise SessionClosedError(self.session_id)
        if self._unobserved.is_set():
            raise Stopped("a cancelled caller did not receive a rejected operation")
        if self._stopped is not None:
            raise Stopped(self._stopped)

    def _execute(self, request: _Request | None) -> int:
        self._check_alive()
        if self._pending:
            if request and self._pending[0].batch != request.batch:
                # A concurrent second retry may already have been satisfied.
                if (prior := self._outcome(request.batch)) is not None:
                    return prior
                # Submitted before the earlier failure became visible.
                if not request.optional:
                    with self._admission:
                        self._pending.append(request)
                self._raise_if_blocked()
            request = self._pending[0]
        if request is None:
            raise Conflict("no failed operation to retry")
        try:
            if self._uncertain is not None:
                try:
                    self._resolve(self._uncertain)
                except OSError as exc:
                    raise Uncertain("temporarily unable to verify or republish the tip") from exc
            sequence = self._commit(request)
        except Conflict:
            self._dequeue()
            raise
        except (Stopped, CorruptJournal) as exc:
            self._stopped = str(exc)
            raise
        except Exception as exc:
            if is_disk_pressure(exc):
                exc.add_note(RECOVERY_HINT)
            if request.optional and self._uncertain is None:
                self._dequeue()
            elif not self._pending:
                with self._admission:
                    self._pending.append(request)
            raise
        self._dequeue()
        self._schedule_cache()
        return sequence

    def _dequeue(self) -> None:
        if self._pending:
            with self._admission:
                self._pending.popleft()

    def _outcome(self, batch: Batch) -> int | None:
        prior = self.view.published(batch)
        if prior is not None and prior < self._first:
            raise Conflict("retry expired; refresh from the published view")
        if batch.operation in self._noops:
            fingerprint, sequence = self._noops[batch.operation]
            if fingerprint != batch.fingerprint():
                raise Conflict("operation ID reused for different content")
            return sequence
        return prior

    def _commit(self, request: _Request) -> int:
        batch = request.batch
        if (prior := self._outcome(batch)) is not None:
            return prior

        # Finish static validation before entering the retryable I/O phase.
        commit_id = uuid4().hex
        try:
            batch = Batch.model_validate_json(batch.encoded())
            lines, fingerprint = wire._encode_request(batch)
            candidate = self.view._apply_batch(batch, fingerprint)
            if candidate is self.view:
                self._noops[batch.operation] = (fingerprint, candidate.sequence)
                return candidate.sequence
            references = set(batch.references())
            new = references.difference(self._snapshot.reachable)
            supplied = {Ref.of(data): data for data in request.objects}
            if not new.issubset(supplied) or not supplied.keys() <= references:
                raise ValueError("missing or unrelated object bytes")
            if any(ref.size > wire.MAX_OBJECT for ref in new):
                raise ValueError("oversized journal object")
            manifest, data = wire._encode(
                self._snapshot.manifest, commit_id, batch, lines, fingerprint
            )
            del lines  # Only the assembled segment is needed during I/O.
        except ValueError as exc:
            raise Conflict(str(exc)) from exc
        retained = self._snapshot.retained + len(data) + sum(ref.size for ref in new)
        if manifest.layout and manifest.depth % packing.WIDTH == 0:
            # Publish the single physical representation with the same CAS.
            manifest, data = packing.seal(self._snapshot, manifest, data)
        path = self._snapshot.path
        self._disk_warning.observe(path.parent)
        with _staging(path) as tmp:
            bodies = {ref: supplied[ref] for ref in new}
            *paths, segment, pointer = _stage_commit(
                Path(tmp), [*bodies.values(), data, manifest.encoded()]
            )
            staged = dict(zip(bodies, paths, strict=True))
            assert manifest.tip is not None
            prepared = Snapshot(
                path,
                manifest,
                candidate,
                self._snapshot.reachable.union(new),
                retained,
                (*self._snapshot.chain, manifest.tip),
                self._snapshot.cached_sequence,
            )
            with self._locks.checkpoint(path), directory(path) as folder:
                if local.read_manifest(folder, self.session_id) != self._snapshot.manifest:
                    raise Stopped("published manifest changed under lease")
                # Linearization against abort. Release is queued behind this job;
                # nothing may interrupt publication/ack after it wins this fence.
                self._check_alive()
                self._link(folder, staged, packing.filename(manifest.tip), segment)
                self._uncertain = prepared
                try:
                    _files.replace(pointer, "session.json", dst_dir_fd=folder)
                    _files.sync(folder)
                    self._acknowledge(prepared)
                except Exception as exc:
                    if request.optional:
                        try:
                            visible = local.read_manifest(folder, self.session_id)
                        except OSError as error:
                            raise Uncertain("unable to determine checkpoint visibility") from error
                        if visible == self._snapshot.manifest:
                            self._uncertain = None
                            raise
                    raise Uncertain("manifest durability requires reconciliation") from exc
        self._index(prepared)
        return candidate.sequence

    def _index(self, snapshot: Snapshot) -> None:
        """Best-effort long-run index; never changes the confirmed manifest."""
        tip = snapshot.manifest.tip
        if tip is None or snapshot.manifest.depth % checkpoint.PAGE_COMMITS:
            return
        try:
            data = checkpoint.encode_page(snapshot)
            with (
                _staging(snapshot.path) as tmp,
                directory(snapshot.path) as folder,
                directory("journal", parent=folder) as segments,
            ):
                staged = _stage(Path(tmp), data)
                _files.replace(staged, checkpoint.page_name(tip), dst_dir_fd=segments)
        except (OSError, ValueError, RuntimeError):
            pass  # safe to rebuild by walking authoritative headers

    @staticmethod
    def _link(
        folder: local.Directory, staged: dict[Ref, Path], filename: str, segment: Path
    ) -> None:
        if staged:
            with directory("objects", parent=folder) as objects:
                # Existing published objects are immutable and verified on acquisition.
                for ref, source in staged.items():
                    try:
                        _files.link(source, ref.digest, dst_dir_fd=objects)
                    except FileExistsError:
                        # Only an unreachable orphan. Verify before replacing its
                        # directory entry in case the previous directory sync failed.
                        local.read_object(objects, ref)
                        _files.replace(source, ref.digest, dst_dir_fd=objects)
                _files.sync(objects)
        with directory("journal", parent=folder) as segments:
            _files.link(segment, filename, dst_dir_fd=segments)
            _files.sync(segments)

    def _acknowledge(self, prepared: Snapshot) -> None:
        self._snapshot = prepared
        self._uncertain = None

    def _resolve(self, prepared: Snapshot) -> None:
        with self._locks.checkpoint(prepared.path), directory(prepared.path) as folder:
            self._check_alive()
            visible = local.read_manifest(folder, self.session_id)
            if visible == prepared.manifest:
                if local.recover(prepared.path, use_checkpoint=False) != prepared:
                    raise CorruptJournal("unexpected state during reconciliation")
                _republish(prepared)
                self._acknowledge(prepared)
            elif visible == self._snapshot.manifest:
                self._uncertain = None  # replace did not happen; retry normally
            else:
                raise CorruptJournal("unexpected tip during reconciliation")
