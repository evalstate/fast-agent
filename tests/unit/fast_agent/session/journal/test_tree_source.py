"""Local legacy tree traversal and its cooperation with ordinary v8 locks."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from fast_agent.session.journal import _tree_source
from fast_agent.session.journal._tree_source import UnsafeLegacyTree, guarded_session, guarded_tree
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
    SessionOwnerLease,
    session_busy_reason,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path.resolve() / "sessions" / "root"
    child = root / "children" / "child"
    grandchild = child / "children" / "grandchild"
    grandchild.mkdir(parents=True)
    return root, child, grandchild


def _owner(store: SessionLockStore, target: Path) -> SessionOwnerLease:
    return store.acquire_owner(target, started_at="now", surface="test", token="test", timeout=0)


def _link(path: Path, target: Path) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/j", path.name, str(target)],
            cwd=path.parent,
            check=True,
        )
    else:
        path.symlink_to(target, target_is_directory=True)


def test_walk_and_lock_every_node_in_legacy_namespace(tree: tuple[Path, Path, Path]) -> None:
    root, child, grandchild = tree
    sibling = root / "children" / "sibling"
    sibling.mkdir()
    store = SessionLockStore(root.parent, create=False)
    with guarded_tree(root, preview=False) as nodes:
        assert list(nodes) == [root, child, grandchild, sibling]
        nodes.verify()
        for path, info in nodes.items():
            assert os.path.samestat(info, path.lstat())
            assert not (path / ".locks").exists()
            with pytest.raises(SessionBusyError):
                _owner(store, path)
            with pytest.raises(SessionCheckpointBusyError), store.checkpoint(path, timeout=0):
                pytest.fail("acquired a checkpoint during migration")
    for path in (root, child, grandchild, sibling):
        _owner(store, path).release()
        with store.checkpoint(path, timeout=0):
            pass


def test_reject_case_alias_on_case_insensitive_volume(tree: tuple[Path, Path, Path]) -> None:
    root, *_ = tree
    alias = root.with_name(root.name.upper())
    if not alias.exists():
        pytest.skip("case-sensitive filesystem")
    with pytest.raises(UnsafeLegacyTree), guarded_tree(alias, preview=False):
        pytest.fail("allowed a second spelling with a different lock key")
    assert not (root.parent / ".locks").exists()


def test_store_contention_is_not_a_busy_owner(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, *_ = tree
    store = SessionLockStore(root.parent)
    with store._namespace_guard():
        monkeypatch.setattr(_tree_source, "_NAMESPACE_TIMEOUT", 0)
        with (
            pytest.raises(UnsafeLegacyTree, match="namespace is busy"),
            guarded_tree(root, preview=False),
        ):
            pytest.fail("ignored a contended namespace")


def test_preview_does_not_provision_any_locks(tree: tuple[Path, Path, Path]) -> None:
    root, *_ = tree
    with guarded_tree(root, preview=True) as nodes:
        assert list(nodes) == list(tree)
    assert not (root.parent / ".locks").exists()

    locks = root.parent / ".locks"
    locks.mkdir()
    with guarded_tree(root, preview=True):
        assert not list(locks.iterdir())
    assert not list(locks.iterdir())


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_busy_grandchild_releases_earlier_locks(
    tree: tuple[Path, Path, Path], preview: bool, checkpoint: bool
) -> None:
    root, child, grandchild = tree
    store = SessionLockStore(root.parent)
    if checkpoint:
        with (
            store.checkpoint(grandchild),
            pytest.raises(SessionCheckpointBusyError) as exc,
            guarded_tree(root, preview=preview),
        ):
            pytest.fail("entered with a busy checkpoint")
    else:
        lease = _owner(store, grandchild)
        try:
            with pytest.raises(SessionBusyError) as exc, guarded_tree(root, preview=preview):
                pytest.fail("entered with a busy owner")
            assert f"local PID {os.getpid()}" in session_busy_reason(exc.value)
        finally:
            lease.release()
    assert exc.value.session_id == grandchild.name
    for path in (root, child):
        _owner(store, path).release()


@pytest.mark.parametrize("component", ["store", "root", "children", "child", "locks"])
def test_reject_directory_links(tree: tuple[Path, Path, Path], component: str) -> None:
    root, child, _ = tree
    path = {
        "store": root.parent,
        "root": root,
        "children": child.parent,
        "child": child,
        "locks": root.parent / ".locks",
    }[component]
    if component == "locks":
        path.mkdir()
    target = path.with_name("renamed")
    path.rename(target)
    _link(path, target)

    with pytest.raises(UnsafeLegacyTree, match="link or reparse"), guarded_tree(root, preview=True):
        pytest.fail("traversed a link")


@pytest.mark.parametrize("name", ["bad name", ".ignored", "latest", "sessions-v9"])
def test_unsafe_child_name(tree: tuple[Path, Path, Path], name: str) -> None:
    root, child, _ = tree
    child.rename(child.with_name(name))
    with pytest.raises(UnsafeLegacyTree, match="unsafe legacy session directory name"):
        with guarded_tree(root, preview=True):
            pytest.fail("walked an unsafe name")


def test_reject_non_directory_in_children(tree: tuple[Path, Path, Path]) -> None:
    root, child, _ = tree
    (child.parent / "orphan").touch()
    with pytest.raises(UnsafeLegacyTree, match="unsafe legacy directory"):
        with guarded_tree(root, preview=True):
            pytest.fail("walked a non-directory")


def test_single_session_guard_does_not_walk_children(tree: tuple[Path, Path, Path]) -> None:
    root, child, _ = tree
    (child.parent / "bad name").touch()
    with guarded_session(root, preview=False) as info:
        assert os.path.samestat(root.lstat(), info)


def test_fails_on_new_child(tree: tuple[Path, Path, Path]) -> None:
    root, child, _ = tree
    with pytest.raises(UnsafeLegacyTree, match="changed during inspection"):
        with guarded_tree(root, preview=False) as nodes:
            child.with_name("new-child").mkdir()
            nodes.verify()


@pytest.mark.skipif(os.name != "posix", reason="Windows pins prevent this rename")
def test_fails_on_child_replacement(tree: tuple[Path, Path, Path]) -> None:
    root, child, _ = tree
    with pytest.raises(UnsafeLegacyTree, match="changed during inspection"):
        with guarded_tree(root, preview=False) as nodes:
            child.rename(child.with_name("renamed"))
            child.mkdir()
            nodes.verify()


@pytest.mark.parametrize(
    ("limit", "reason"), [("TREE_MAX_DEPTH", "depth limit"), ("TREE_MAX_NODES", "session limit")]
)
def test_tree_limits(
    tree: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, limit: str, reason: str
) -> None:
    monkeypatch.setattr(_tree_source, limit, 1)
    with pytest.raises(UnsafeLegacyTree, match=reason), guarded_tree(tree[0], preview=True):
        pytest.fail("walked an oversized tree")


def test_reject_linked_lock_file(tree: tuple[Path, Path, Path]) -> None:
    root, child, _ = tree
    store = SessionLockStore(root.parent)
    target = root.parent / "unrelated"
    target.write_bytes(b"untouched")
    lock = store.directory / f"{store.lock_key_for(child)}.owner.lock"
    lock.hardlink_to(target)
    with pytest.raises(UnsafeLegacyTree, match="unsafe legacy lock file"):
        with guarded_tree(root, preview=False):
            pytest.fail("held a linked lock")
    assert target.read_bytes() == b"untouched"
