"""Native Windows preflight with synthetic token and volume capabilities."""

from __future__ import annotations

import ctypes as c
import sys
from ctypes import wintypes as w
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="native Windows storage")

# Win32 GetVolumeInformationW flags, independent of the adapter's definitions.
_HARD_LINKS = 0x00400000
_POSIX_UNLINK_RENAME = 0x00000400


@pytest.fixture
def mismatched_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.session.journal import _windows

    create_sid = _windows._api(
        _windows._security,
        "CreateWellKnownSid",
        w.BOOL,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.POINTER(w.DWORD),
    )
    sid = c.create_string_buffer(68)  # SECURITY_MAX_SID_SIZE
    size = w.DWORD(c.sizeof(sid))
    assert create_sid(26, None, sid, c.byref(size))  # WinBuiltinAdministratorsSid
    get_token_information = _windows._token

    def get_token(handle: int, kind: int, buffer: c.Array[c.c_char], *args: object) -> int:
        if kind == 4:  # TokenOwner: inject a group SID distinct from any user.
            c.c_void_p.from_buffer(buffer).value = c.addressof(sid)
            return 1
        return get_token_information(handle, kind, buffer, *args)

    monkeypatch.setattr(_windows, "_token", get_token)


@pytest.mark.usefixtures("mismatched_owner")
def test_provision_rejects_different_owner_without_creating_store(tmp_path: Path) -> None:
    from fast_agent.session.journal import _windows

    with pytest.raises(ValueError, match="non-elevated terminal"):
        _windows.prepare(tmp_path, create=True)
    assert not (tmp_path / "sessions-v9").exists()


def test_mismatched_owner_cannot_leave_unusable_store_entries(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    from fast_agent.session.journal import _windows

    _windows.prepare(tmp_path, create=True)
    request.getfixturevalue("mismatched_owner")
    store = tmp_path / "sessions-v9"
    lock = store / "lease.lock"
    with pytest.raises(ValueError, match="non-elevated terminal"), _windows.NativeLock(lock, 0, 0):
        pytest.fail("the lock was acquired despite a mismatched owner")
    with (
        _windows.directory(store) as folder,
        pytest.raises(ValueError, match="non-elevated terminal"),
    ):
        _windows.mkdir("new", dir_fd=folder)
    assert not list(store.iterdir())


@pytest.mark.usefixtures("mismatched_owner")
def test_key_creation_cannot_strand_an_administrator_owned_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.session._windows_key import journal_key

    root = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(root))

    with pytest.raises(ValueError, match="non-elevated terminal"):
        journal_key(create=True)
    assert not root.exists()


@pytest.mark.parametrize(
    ("filesystem", "capabilities", "writable"),
    [
        ("NTFS", _HARD_LINKS | _POSIX_UNLINK_RENAME, True),
        ("ReFS", _HARD_LINKS | _POSIX_UNLINK_RENAME, True),
        ("ReFS", _HARD_LINKS, False),
        ("ReFS", _POSIX_UNLINK_RENAME, False),
    ],
)
def test_writable_volume_requires_both_capabilities_before_creating_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filesystem: str,
    capabilities: int,
    writable: bool,
) -> None:
    from fast_agent.session.journal import _windows

    def volume(
        _root: str,
        _label: object,
        _label_size: int,
        _serial: object,
        _max_name: object,
        flags: Any,
        name: c.Array[c.c_wchar],
        _name_size: int,
    ) -> int:
        c.cast(flags, c.POINTER(w.DWORD)).contents.value = capabilities
        name.value = filesystem
        return 1

    monkeypatch.setattr(_windows, "_volume", volume)

    # Read-only use (e.g. migration input) needs neither capability.
    _windows.prepare(tmp_path, create=False)
    assert not (tmp_path / "sessions-v9").exists()

    if writable:
        _windows.prepare(tmp_path, create=False, writable=True)
        assert not (tmp_path / "sessions-v9").exists()
        _windows.prepare(tmp_path, create=True)
        assert (tmp_path / "sessions-v9").is_dir()
    else:
        with pytest.raises(ValueError, match="hard links and POSIX rename"):
            _windows.prepare(tmp_path, create=False, writable=True)
        with pytest.raises(ValueError, match="hard links and POSIX rename"):
            _windows.prepare(tmp_path, create=True)
        assert not (tmp_path / "sessions-v9").exists()
