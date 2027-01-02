"""Native operations for the Windows journal.

The resolved application home is trusted. Only support locally attached NTFS
and ReFS, CPython's private mkdir ACL and generated, exact journal names.
A directory flush must succeed; this is NOT a power-loss guarantee.
"""

from __future__ import annotations

import ctypes as c
import os
import re
import stat
import sys
import time
from contextlib import ExitStack, contextmanager
from ctypes import wintypes as w
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from filelock import Timeout

if TYPE_CHECKING:
    from collections.abc import Generator

if sys.platform != "win32":
    raise ImportError("native Windows storage only")

import msvcrt

_kernel = c.WinDLL("kernel32", use_last_error=True)
_security = c.WinDLL("advapi32", use_last_error=True)


def _api(lib: c.CDLL, name: str, result: type, *args: type) -> Any:
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


_D, _H, _S, _P = w.DWORD, w.HANDLE, w.LPCWSTR, c.c_void_p
_create = _api(_kernel, "CreateFileW", _H, _S, _D, _D, _P, _D, _D, _H)
_close = _api(_kernel, "CloseHandle", w.BOOL, _H)
_flush = _api(_kernel, "FlushFileBuffers", w.BOOL, _H)
_lock = _api(_kernel, "LockFileEx", w.BOOL, _H, _D, _D, _D, _D, _P)
_info = _api(_kernel, "GetFileInformationByHandleEx", w.BOOL, _H, c.c_int, _P, _D)
_set = _api(_kernel, "SetFileInformationByHandle", w.BOOL, _H, c.c_int, _P, _D)
_find = _api(_kernel, "FindFirstFileW", _H, _S, _P)
_end_find = _api(_kernel, "FindClose", w.BOOL, _H)
_mount = _api(_kernel, "GetVolumePathNameW", w.BOOL, _S, _P, _D)
_drive = _api(_kernel, "GetDriveTypeW", w.UINT, _S)
_volume = _api(_kernel, "GetVolumeInformationW", w.BOOL, _S, _P, _D, _P, _P, _P, _P, _D)
_free = _api(_kernel, "LocalFree", _P, _P)
_token = _api(_security, "GetTokenInformation", w.BOOL, _H, c.c_int, _P, _D, _P)
_get_security = _api(_security, "GetSecurityInfo", _D, _H, c.c_int, _D, _P, _P, _P, _P, _P)
_equal = _api(_security, "EqualSid", w.BOOL, _P, _P)
_sddl = _api(
    _security, "ConvertSecurityDescriptorToStringSecurityDescriptorW", w.BOOL, _P, _D, _D, _P, _P
)

_READ, _WRITE, _DELETE = 0x80000000, 0x40000000, 0x10000
_SHARE_READ, _SHARE_WRITE, _SHARE_DELETE = 1, 2, 4
_NOFOLLOW, _BACKUP = 0x00200000, 0x02000000
_OPEN_EXISTING, _OPEN_ALWAYS = 3, 4


def _check(ok: int) -> None:
    if not ok:
        raise c.WinError(c.get_last_error())


# CPython mkdir(0o700) and inherited children. Only OWNER RIGHTS, SYSTEM
# and Administrators; reject null/unknown/extra grants.
# Replacing a pinned manifest clears INHERITED_ACE on the retired file.
# Its three principals and grants must still match exactly. Directories
# must always propagate the private grants to newly created children.
_PRIVATE_ACLS = {
    flags: tuple(f"A;{flags};FA;;;{sid})" for sid in ("BA", "OW", "SY"))
    for flags in ("OICI", "OICIID", "ID", "")
}


# Win32 pseudo-handles: GetCurrentProcessToken, GetCurrentThreadEffectiveToken.
_PROCESS_TOKEN, _EFFECTIVE_TOKEN = -4, -6
_TOKEN_USER, _TOKEN_OWNER = 1, 4


def _token_info(handle: int, kind: int) -> c.Array[c.c_char]:
    # TokenUser and TokenOwner both start with a SID pointer into the buffer.
    token = c.create_string_buffer(256)
    _check(_token(handle, kind, token, c.sizeof(token), c.byref(_D())))
    return token


def require_user_owner() -> None:
    """Reject a write before it can strand a private file owned by Administrators."""
    user = _token_info(_PROCESS_TOKEN, _TOKEN_USER)
    owner = _token_info(_EFFECTIVE_TOKEN, _TOKEN_OWNER)
    if not _equal(_P.from_buffer(user), _P.from_buffer(owner)):
        raise ValueError(
            "Windows session storage requires new files to be owned by the current user. "
            "Run fast-agent from a non-elevated terminal as that user."
        )


def _private(handle: int, *, folder: bool = False) -> None:
    token = _token_info(_PROCESS_TOKEN, _TOKEN_USER)
    owner, acl, descriptor = _P(), _P(), _P()
    # SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION.
    error = _get_security(
        handle, 1, 5, c.byref(owner), None, c.byref(acl), None, c.byref(descriptor)
    )
    if error:
        raise c.WinError(error)
    try:
        if not owner or not acl or not _equal(owner, _P.from_buffer(token)):
            raise ValueError("expected a private journal owned by the process user")
        text = w.LPWSTR()
        _check(_sddl(descriptor, 1, 4, c.byref(text), None))
        try:
            control, *entries = (text.value or "").split("(")
            flags = ("OICI", "OICIID") if folder else ("ID", "")
            grants = tuple(sorted(entries))
            if control not in ("D:", "D:P", "D:AI", "D:PAI") or not any(
                grants == _PRIVATE_ACLS[tag] for tag in flags
            ):
                raise ValueError("expected a private journal ACL")
        finally:
            _free(text)
    finally:
        _free(descriptor)


def exact(path: Path) -> None:
    # Check the directory entry's spelling, not the final path of
    # the handle (a concurrent manifest switch can retire that path).
    entry = w.WIN32_FIND_DATAW()
    search = _find(str(path), c.byref(entry))
    if search == _H(-1).value:
        raise c.WinError(c.get_last_error())
    _end_find(search)
    if entry.cFileName != path.name:
        raise ValueError("expected exact journal component name")


def _open(
    path: Path,
    access: int,
    share: int,
    *,
    folder: bool = False,
    create: bool = False,
    private: bool = True,
) -> int:
    if create and private:
        require_user_owner()
    flags = _NOFOLLOW | (_BACKUP if folder else 0)
    handle = _create(
        str(path),
        access | 0x20000,
        share,
        None,
        _OPEN_ALWAYS if create else _OPEN_EXISTING,
        flags,
        None,
    )
    if handle == _H(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        info = (_D * 2)()
        _check(_info(handle, 9, info, c.sizeof(info)))  # FileAttributeTagInfo
        if (
            info[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or bool(info[0] & stat.FILE_ATTRIBUTE_DIRECTORY) != folder
        ):
            raise ValueError("unexpected journal file type or reparse point")
        if private:
            _private(handle, folder=folder)
            exact(path)
        return handle
    except BaseException:
        _close(handle)
        raise


@dataclass(frozen=True, slots=True)
class Directory:
    path: Path
    handle: int


@contextmanager
def directory(path: Path | str, *, parent: Directory | None = None) -> Generator[Directory]:
    # Pin each component below the trusted home without FILE_SHARE_DELETE.
    with ExitStack() as stack:
        if parent is None:
            target = Path(path)
            # Walk from the outer store even for children with their own
            # sessions-v9 directory. Never resolve away a junction in between.
            try:
                boundary = target.parts.index("sessions-v9")
            except ValueError as exc:
                raise ValueError("expected a journal path") from exc
            parts = target.parts[boundary:]
            current = Path(*target.parts[:boundary])
        else:
            parts = (str(path),)
            current = parent.path
        for part in parts:
            if (
                not part
                or part in (".", "..")
                or part.endswith((" ", "."))
                or any(ch in part for ch in ":/\\")
            ):
                raise ValueError("invalid journal component")
            current /= part
            handle = _open(current, _READ | _WRITE, _SHARE_READ | _SHARE_WRITE, folder=True)
            stack.callback(_close, handle)
        yield Directory(current, handle)


# GetVolumeInformationW FILE_SUPPORTS_* capabilities, not filesystem versions.
_HARD_LINKS = 0x00400000
_POSIX_UNLINK_RENAME = 0x00000400


def prepare(home: Path, *, create: bool, writable: bool = False) -> None:
    """Validate the volume, and optionally provision the v9 store."""
    fs = c.create_unicode_buffer(32)
    if len(home.drive) != 2 or _drive(home.anchor) != 3:
        raise ValueError("journal requires a fixed local volume")
    mount = c.create_unicode_buffer(32768)
    _check(_mount(str(home), mount, len(mount)))
    if Path(mount.value) != Path(home.anchor):
        raise ValueError("journal requires an unmounted local drive root")
    flags = _D()
    _check(_volume(home.anchor, None, 0, None, None, c.byref(flags), fs, len(fs)))
    if fs.value not in ("NTFS", "ReFS"):
        raise ValueError("journal requires NTFS or ReFS")
    if create or writable:
        require_user_owner()
        required = _HARD_LINKS | _POSIX_UNLINK_RENAME
        if flags.value & required != required:
            raise ValueError(
                f"The {fs.value} volume at {home.anchor} does not support the hard links "
                "and POSIX rename required for journal writes. Use a supported local volume."
            )
    if create:
        handle = _open(home, _WRITE, _SHARE_READ | _SHARE_WRITE, folder=True, private=False)
        try:
            (home / "sessions-v9").mkdir(mode=0o700, exist_ok=True)
            _check(_flush(handle))
        finally:
            _close(handle)


def sync(folder: Directory) -> None:
    _check(_flush(folder.handle))


@contextmanager
def opened(
    folder: Directory, name: str, *, lock: bool = False, create: bool = True
) -> Generator[tuple[int, os.stat_result]]:
    share = _SHARE_READ | (_SHARE_WRITE if lock else _SHARE_DELETE)
    access = _READ | (_WRITE if lock else 0)
    handle = _open(folder.path / name, access, share, create=lock and create)
    try:
        flags = os.O_BINARY | os.O_NOINHERIT | (os.O_RDWR if lock else os.O_RDONLY)
        fd = msvcrt.open_osfhandle(handle, flags)
    except BaseException:
        _close(handle)
        raise
    try:
        info = os.fstat(fd)
        if lock and (info.st_nlink != 1 or not stat.S_ISREG(info.st_mode)):
            raise ValueError("expected a single-link journal lock")
        yield fd, info
    finally:
        os.close(fd)


def link(source: Path, name: str, *, dst_dir_fd: Directory) -> None:
    os.link(source, dst_dir_fd.path / name)


class _Rename(c.Structure):
    _fields_ = [("flags", _D), ("root", _H), ("length", _D), ("name", w.WCHAR * 1)]


def replace(source: Path, name: str, *, dst_dir_fd: Directory) -> None:
    # FileRenameInfoEx: REPLACE_IF_EXISTS | POSIX_SEMANTICS. No unlink
    # fallback: old readers must retain the old inode across this switch.
    dest = str(dst_dir_fd.path / name).encode("utf-16-le")
    buf = c.create_string_buffer(c.sizeof(_Rename) + len(dest))
    info = _Rename.from_buffer(buf)
    info.flags, info.length = 3, len(dest)
    c.memmove(c.addressof(buf) + _Rename.name.offset, dest, len(dest))
    delays = iter((0.005, 0.015, 0.045))
    while True:
        try:
            handle = _open(source, _DELETE, _SHARE_READ | _SHARE_DELETE)
            try:
                _check(_set(handle, 22, buf, len(buf)))
                return
            finally:
                _close(handle)
        except OSError as exc:
            delay = next(delays, None)
            if exc.winerror != 32 or delay is None:  # ERROR_SHARING_VIOLATION
                raise
            time.sleep(delay)


def try_lock(fd: int, *, exclusive: bool) -> None:
    # One byte at offset zero, even on an empty file. Closing releases it.
    overlapped = (c.c_size_t * 5)()
    if not _lock(msvcrt.get_osfhandle(fd), 3 if exclusive else 1, 0, 1, 0, overlapped):
        error = c.get_last_error()
        if error == 33:  # ERROR_LOCK_VIOLATION
            raise BlockingIOError("journal lock held")
        raise c.WinError(error)


def validate_id(sid: str) -> None:
    """Reject DOS devices, path syntax, stream names and normalized aliases."""
    if (
        not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}", sid)
        or sid.endswith(".")
        or sid.lower() in ("latest", "sessions-v9")
        or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9]", sid.partition(".")[0], re.I)
    ):
        raise ValueError("invalid Windows journal ID")


def mkdir(name: str, *, dir_fd: Directory) -> None:
    require_user_owner()
    (dir_fd.path / name).mkdir(mode=0o700)


def checked_stat(name: str, *, dir_fd: Directory) -> os.stat_result:
    if name.endswith(".lock"):
        with opened(dir_fd, name, lock=True, create=False) as (_, info):
            return info
    with opened(dir_fd, name) as (_, info):
        return info


def unlink(name: str, *, dir_fd: Directory) -> None:
    # Mark the checked file itself for deletion, never a later path occupant.
    handle = _open(dir_fd.path / name, _DELETE, _SHARE_READ | _SHARE_DELETE)
    try:
        delete = w.BOOL(True)
        _check(_set(handle, 4, c.byref(delete), c.sizeof(delete)))  # FileDispositionInfo
    finally:
        _close(handle)


def listdir(folder: Directory) -> list[str]:
    return os.listdir(folder.path)


def lock_fd(fd: int, timeout: float, poll_interval: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            try_lock(fd, exclusive=True)
            return
        except BlockingIOError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Timeout(str(fd)) from exc
            time.sleep(min(poll_interval, remaining))


class NativeLock:
    """Persistent private lock. Ownership may transfer to the journal worker."""

    def __init__(self, path: Path, timeout: float, poll_interval: float) -> None:
        self.path = path
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._handles: ExitStack | None = None

    def acquire(self) -> None:
        with ExitStack() as stack:
            folder = stack.enter_context(directory(self.path.parent))
            fd, _ = stack.enter_context(opened(folder, self.path.name, lock=True))
            lock_fd(fd, self.timeout, self.poll_interval)
            self._handles = stack.pop_all()

    def release(self) -> None:
        if self._handles is not None:
            self._handles.close()
            self._handles = None

    def __enter__(self) -> NativeLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
