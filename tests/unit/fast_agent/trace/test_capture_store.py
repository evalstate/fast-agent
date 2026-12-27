"""The SDK can discover published executions without importing saved chat histories."""

from __future__ import annotations

import json
import os
import shutil
from importlib.metadata import version
from typing import TYPE_CHECKING

import atif
import pytest
from atif import cli
from atif.adapters import AdapterRegistry, SessionRef

from fast_agent import trace
from fast_agent.atif_store import FastAgentStore
from fast_agent.trace.writer import journal_path

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    registry.register(FastAgentStore())
    return registry


async def _capture(path: Path) -> str:
    async with trace.capture_run(path, session_id="shared-chat") as run:
        assert run is not None
        with trace.invocation("named-agent", ["sensitive prompt"]):
            trace.note("test.receipt", value="preserved")
        return run.context.run_id


@pytest.mark.parametrize("suffix", ["", ".gz"])
async def test_explicit_capture_directory_and_sdk_reopen(
    tmp_path: Path, registry: AdapterRegistry, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    root = tmp_path / "captures"
    older = root / "one.atif.jsonl"
    newer = root / f"two.atif.jsonl{suffix}"
    first, second = await _capture(older), await _capture(newer)
    os.utime(journal_path(older), (1, 1))
    await _capture(root / "two.children" / "child.atif.jsonl")
    monkeypatch.chdir(root)
    monkeypatch.delenv("FAST_AGENT_ATIF_DIR", raising=False)
    assert registry.discover_sessions() == []

    monkeypatch.setenv("FAST_AGENT_ATIF_DIR", str(root))
    assert registry.discover_sessions("fast-agent", location=tmp_path) == []
    refs = registry.discover_sessions("fast-agent")
    assert [ref.session_id for ref in refs] == [second, first]
    assert all(ref.path is None and ref.agent == "fast-agent" and not ref.extra for ref in refs)

    # Like CLI --latest, open again with the pathless ref. No action remapping,
    # session ID rewriting, lost receipts or manufactured timestamps.
    _, *events = atif.iter_raw_records(journal_path(newer))
    with registry.open_store("fast-agent") as store:
        assert list(store.iter_events(refs[0])) == events
        assert store.load(first).sessions[0].session_id == "shared-chat"
        destination = tmp_path / "copy.atif-e.jsonl"
        result = store.convert(refs[0], destination, to_format="atif-e@2.0")
    assert not result.has_errors
    assert list(atif.iter_raw_records(destination))[1:] == events


async def test_store_skips_broken_gzip_and_mixed_pairs(
    tmp_path: Path, registry: AdapterRegistry
) -> None:
    good = await _capture(tmp_path / "good.atif.jsonl")
    output = tmp_path / "mixed.atif.jsonl.gz"
    await _capture(output)
    output.rename(tmp_path / "mixed.atif.jsonl")
    (tmp_path / "bad.atif-e.jsonl.gz").write_bytes(b"\x1f\x8b")
    [ref] = registry.discover_sessions("fast-agent", location=tmp_path)
    assert ref.session_id == good


async def test_ignore_incomplete_foreign_and_mismatched_pairs(
    tmp_path: Path, registry: AdapterRegistry
) -> None:
    output = tmp_path / "capture.atif.jsonl"
    journal = journal_path(output)
    async with trace.capture_run(output):
        assert registry.discover_sessions("fast-agent", location=tmp_path) == []
    other = tmp_path / "other.atif.jsonl"
    await _capture(other)
    other.replace(output)
    assert registry.discover_sessions("fast-agent", location=tmp_path) == []

    journal_path(other).replace(journal)
    rows = list(atif.iter_raw_records(journal))
    session = rows[1]["event"]["session"]
    session["extensions"]["ai.fast-agent"]["producer"]["name"] = "other"
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert registry.discover_sessions("fast-agent", location=tmp_path) == []
    journal.write_bytes(b"not JSON")
    assert registry.discover_sessions("fast-agent", location=tmp_path) == []


async def test_empty_execution_is_valid_but_torn_journal_is_not(
    tmp_path: Path, registry: AdapterRegistry
) -> None:
    output = tmp_path / "empty.atif.jsonl"
    async with trace.capture_run(output):
        pass
    with registry.open_store("fast-agent", location=tmp_path) as store:
        [ref] = store.discover()
        assert not store.load(ref).trajectories[0].steps
        journal = journal_path(output)
        journal.write_bytes(journal.read_bytes() + b'{"type":"event"')
        with pytest.raises(ValueError, match="Invalid capture"):
            list(store.iter_events(ref))


async def test_duplicate_run_ids_and_forged_paths_are_not_selectors(
    tmp_path: Path, registry: AdapterRegistry
) -> None:
    source = tmp_path / "one.atif.jsonl"
    run_id = await _capture(source)
    with registry.open_store("fast-agent", location=tmp_path) as store:
        [ref] = store.discover()
        assert ref.session_id == run_id
        duplicate = tmp_path / "duplicate.atif.jsonl"
        shutil.copyfile(source, duplicate)
        shutil.copyfile(journal_path(source), journal_path(duplicate))
        assert store.discover() == []
        with pytest.raises(FileNotFoundError):
            list(store.iter_events(ref))
        forged = SessionRef(session_id="../one", path=journal_path(source))
        with pytest.raises(FileNotFoundError):
            store.load(forged)


@pytest.mark.skipif(os.name != "posix", reason="Link permissions depend on Windows configuration")
async def test_no_link_traversal(tmp_path: Path, registry: AdapterRegistry) -> None:
    output = tmp_path / "originals" / "one.atif.jsonl"
    await _capture(output)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    assert registry.discover_sessions("fast-agent", location=alias / "originals")
    root = tmp_path / "captures"
    root.symlink_to(output.parent, target_is_directory=True)
    assert registry.discover_sessions("fast-agent", location=root) == []
    root.unlink()
    root.mkdir()
    copy = root / output.name
    shutil.copyfile(output, copy)
    journal_path(copy).symlink_to(journal_path(output))
    assert registry.discover_sessions("fast-agent", location=root) == []
    journal_path(copy).unlink()
    shutil.copyfile(journal_path(output), journal_path(copy))
    [ref] = registry.discover_sessions("fast-agent", location=root)
    copy.unlink()
    copy.hardlink_to(output)
    with registry.open_store("fast-agent", location=root) as store:
        with pytest.raises(FileNotFoundError):
            store.load(ref)


@pytest.mark.parametrize("suffix", ["", ".gz"])
async def test_installed_entry_point_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    root = tmp_path / "private"
    run_id = await _capture(root / f"sensitive.atif.jsonl{suffix}")
    monkeypatch.setenv("FAST_AGENT_ATIF_DIR", str(root))
    assert cli.main(["agents", "fast-agent", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["source"] == "plugin"
    assert info["version"] == version("fast-agent-mcp")
    assert info["capabilities"] == ["store"]
    assert cli.main(["sessions", "fast-agent", "--json"]) == 0
    listing = capsys.readouterr().out
    assert "sensitive" not in listing
    [ref] = json.loads(listing)
    assert ref["session_id"] == run_id and ref["path"] is None

    for selector in (["--latest"], ["--session", run_id]):
        dest = tmp_path / f"{selector[0]}.atif.jsonl"
        assert cli.main(["convert", "--from", "fast-agent", *selector, "-o", str(dest)]) == 0
        assert not atif.validate(dest)

    monkeypatch.delenv("FAST_AGENT_ATIF_DIR")
    out = tmp_path / "sync"
    assert cli.main(["sync", "--from", "fast-agent", "--in", str(root), "--out", str(out)]) == 0
    assert not atif.validate(out / f"{run_id}.atif.jsonl")
