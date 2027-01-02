"""Synthetic offline copies only. No live sessions, keys or configuration."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest
from mcp_types import ResourceLink, TextContent

from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.mcp.common import McpDestination
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.ptc.catalog import PtcBindings, ToolRoute
from fast_agent.ptc.store import AUTO_RETAINED_MAX_BYTES, SandboxStore
from fast_agent.ptc.stored_exec import describe_helper
from fast_agent.ptc.transcript import ChildSnapshot, SandboxResult, session_transcript_metadata
from fast_agent.session.journal.legacy import read_baseline
from fast_agent.session.ptc_checkpoint import HelperScope

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX journal")


def _snapshot(folder: Path, *, version: object = 8, agent: str = "dev", **fields: object) -> None:
    # Active and selected agents need not be the same. No sibling files are copied.
    payload = {
        "schema_version": version,
        "session_id": "original-id",
        "created_at": "2026-01-01T00:00:00Z",
        "last_activity": "2026-02-01T00:00:00Z",
        "continuation": {
            "active_agent": "other",
            "cwd": "/not/the/current/directory",
            "agents": {
                agent: {"history_file": "history_dev.json", **fields},
                "other": {"history_file": "history_other.json"},
            },
        },
        "execution": {"resumable": False, "status": "running"},
    }
    (folder / "session.json").write_text(json.dumps(payload))


@pytest.mark.parametrize("version", range(4, 9))
def test_selected_history_is_inert_and_not_merged(tmp_path: Path, version: int) -> None:
    agent = "A /b.한!"
    name = "history_A__b.한.json"
    _snapshot(tmp_path, version=version, agent=agent, history_file=name)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="{{prompt}}")],
            is_template=True,
        ),
        PromptMessageExtended(
            role="user",
            content=[ResourceLink(type="resource_link", name="ref", uri="file:///missing")],
            channels={"opaque": [TextContent(type="text", text="retained")]},
        ).ensure_timestamp(),
    ]
    (tmp_path / name).write_bytes(to_json_bytes(messages))
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}

    baseline = read_baseline(tmp_path, agent)
    assert baseline.version == version
    assert baseline.messages == messages
    assert baseline.archives == ()
    assert baseline.store is None and baseline.bindings is None
    assert not baseline.stripped
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()} == before


def test_private_tool_transcript(tmp_path: Path) -> None:
    _snapshot(tmp_path)
    result = SandboxResult(content=[TextContent(type="text", text="one\ntwo")])
    result.meta = {FAST_AGENT_PTC_CALLS: [{"id": "child", "tool": "docs__get"}]}
    result.transcript = {"child": ChildSnapshot(text="child output")}
    result.section_lengths = (3, 3)
    messages = [PromptMessageExtended(role="user", content=[], tool_results={"s": result})]
    (tmp_path / "history_dev.json").write_bytes(
        to_json_bytes(messages, metadata=session_transcript_metadata(messages))
    )
    assert read_baseline(tmp_path, "dev").messages == messages


@pytest.mark.asyncio
async def test_registry_requires_explicit_stripping_without_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("an imported registry must never be verified or re-sealed")

    monkeypatch.setattr(HelperScope, "verify", forbidden)
    monkeypatch.setattr(HelperScope, "seal", forbidden)
    route = {
        "origin": "mcp",
        "name": "docs__get",
        "destination": {"server_name": "docs", "tool_name": "get"},
    }
    _snapshot(
        tmp_path,
        ptc_store_file="ptc_store_dev.json",
        ptc_bindings={
            "functions": {"fetch": route},
            "listed": {"docs__get": route},
            "helper_names": ["old_helper"],
        },
    )
    (tmp_path / "history_dev.json").write_bytes(to_json_bytes([]))
    source = SandboxStore()
    value = (b"data", {1: {"functions": "ordinary data"}})
    await source.functions()["store"]("value", value)
    assert source.retain_output("visible") == "truncated_output_1"
    forgotten = source.retain_output("forgotten")
    await source.functions()["forget"](forgotten)
    payload = json.loads(source.to_state())
    payload.update(functions={"untrusted": "not a checkpoint"}, functions_mac="0" * 64)
    (tmp_path / "ptc_store_dev.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="data_only=True"):
        read_baseline(tmp_path, "dev")

    baseline = read_baseline(tmp_path, "dev", data_only=True)
    assert baseline.stripped
    expected = ToolRoute("mcp", "docs__get", McpDestination("docs", "get"))
    assert baseline.bindings == PtcBindings(
        {"fetch": expected}, {"docs__get": expected}, ("old_helper",)
    )
    store = baseline.store
    assert store is not None and store.function_state is None
    assert store.to_state() == source.to_state()
    assert await store.functions()["load"]("value") == value
    assert store.retain_output("new") == "truncated_output_3"


@pytest.mark.parametrize("extra", [{}, {"auto_keys": ["truncated_output_7"]}])
def test_old_data_without_counter_or_registry(tmp_path: Path, extra: dict[str, object]) -> None:
    _snapshot(tmp_path, version=6, ptc_store_file="ptc_store_dev.json")
    (tmp_path / "history_dev.json").write_bytes(to_json_bytes([]))
    (tmp_path / "ptc_store_dev.json").write_text(
        json.dumps({"version": 1, "values": {"truncated_output_7": "saved"}, **extra})
    )
    baseline = read_baseline(tmp_path, "dev", data_only=True)
    assert not baseline.stripped and baseline.store is not None
    assert baseline.store.retain_output("new") == "truncated_output_8"


@pytest.mark.asyncio
async def test_inert_helper_hints_and_unordered_set_tags(tmp_path: Path) -> None:
    _snapshot(tmp_path, ptc_store_file="ptc_store_dev.json")
    (tmp_path / "history_dev.json").write_bytes(to_json_bytes([]))
    source = SandboxStore()
    declaration = describe_helper("def one(): return 1")
    assert declaration is not None
    await source.functions(literal=("src", declaration))["store"]("src", declaration.source)
    document = json.loads(source.to_state())
    document["values"]["set"] = {"$set": [3, 2, 1]}
    path = tmp_path / "ptc_store_dev.json"
    path.write_text(json.dumps(document))
    store = read_baseline(tmp_path, "dev").store
    assert store is not None and store.literal_source("src") is None
    assert store.helpers.checkpoint() == source.helpers.checkpoint()
    assert await store.functions()["load"]("set") == {1, 2, 3}

    # Raw restore would silently sanitize the author while retaining the entry.
    document["helper_index"]["src"]["author"] = "invalid\nname"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="sandbox"):
        read_baseline(tmp_path, "dev", data_only=True)


@pytest.mark.parametrize(
    "extra",
    [
        {"auto_keys": ["missing"]},
        {"auto_keys": ["saved"]},
        {"last_output_index": "3"},
        {"last_output_index": -1},
        {"last_output_index": 10**190},
        {"helper_index": None},
        {"helper_index": {"saved": {"revision": "stale"}}},
        {"values": {"nested": [{"$bytes": "!!!"}]}},
        {"values": {"saved": {"$set": [1, 1]}}},
        {"values": {"saved": {"$dict": [[[], 1]]}}},
        {"values": {"saved": {"$unknown": 1}}},
        {"values": {"": "data"}},
        {"values": {"x" * 201: "data"}},
        {
            "values": {f"truncated_output_{n}": n for n in range(1, 10)},
            "auto_keys": [f"truncated_output_{n}" for n in range(1, 10)],
        },
        {"unexpected": True},
    ],
)
def test_reject_damaged_sandbox(tmp_path: Path, extra: dict[str, object]) -> None:
    _snapshot(tmp_path, ptc_store_file="ptc_store_dev.json")
    (tmp_path / "history_dev.json").write_bytes(to_json_bytes([]))
    (tmp_path / "ptc_store_dev.json").write_text(
        json.dumps({"version": 1, "values": {"saved": "data"}, **extra})
    )
    with pytest.raises(ValueError, match="sandbox|store key"):
        read_baseline(tmp_path, "dev")


def test_reject_oversized_automatic_output(tmp_path: Path) -> None:
    _snapshot(tmp_path, ptc_store_file="ptc_store_dev.json")
    (tmp_path / "history_dev.json").write_bytes(to_json_bytes([]))
    key = "truncated_output_1"
    payload = {"version": 1, "values": {key: "x" * AUTO_RETAINED_MAX_BYTES}, "auto_keys": [key]}
    (tmp_path / "ptc_store_dev.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="output handle"):
        read_baseline(tmp_path, "dev")


_CALL = {"method": "tools/call", "params": {"name": "read"}}


@pytest.mark.parametrize(
    "change",
    [
        {"role": "user"},
        {"stop_reason": "endTurn"},
        {"tool_results": {"call": {"content": []}}},
        {"tool_calls": {}},
        {"tool_calls": {"": _CALL}},
        {"tool_calls": {" ": _CALL}},
        {"tool_calls": {"call": {"method": "tools/call", "params": {"name": ""}}}},
        {"tool_calls": {"x" * 257: _CALL}},
        {"tool_calls": {str(n): _CALL for n in range(65)}},
    ],
)
def test_reject_unrepairable_pending_request(tmp_path: Path, change: dict[str, object]) -> None:
    _snapshot(tmp_path)
    request = {
        "role": "assistant",
        "content": [],
        "stop_reason": "toolUse",
        "tool_calls": {"call": _CALL},
    }
    path = tmp_path / "history_dev.json"
    path.write_text(json.dumps({"messages": [{**request, **change}]}))
    with pytest.raises(ValueError):
        read_baseline(tmp_path, "dev")


@pytest.mark.parametrize("version", [3, 9, True, 8.0, "8"])
def test_reject_unsupported_versions(tmp_path: Path, version: object) -> None:
    _snapshot(tmp_path, version=version)
    with pytest.raises(ValueError, match="version"):
        read_baseline(tmp_path, "dev")


def test_no_fallback_to_active_or_only_copied_agent(tmp_path: Path) -> None:
    _snapshot(tmp_path)
    (tmp_path / "history_dev.json").write_bytes(to_json_bytes([]))
    with pytest.raises(ValueError, match="agent"):
        read_baseline(tmp_path, "missing")


@pytest.mark.parametrize(
    "history,store",
    [
        (None, None),
        ("../history_dev.json", None),
        ("history_other.json", None),
        ("history_dev_previous.json", None),
        ("history_dev.json", "/tmp/ptc_store_dev.json"),
        ("history_dev.json", "ptc_store_other.json"),
    ],
)
def test_reject_foreign_names_before_opening_files(
    tmp_path: Path, history: str | None, store: str | None
) -> None:
    _snapshot(tmp_path, history_file=history, ptc_store_file=store)
    with pytest.raises(ValueError, match="filename"):
        read_baseline(tmp_path, "dev")


@pytest.mark.parametrize(
    "row",
    [
        "null",
        '{"role":"assistant"}',
        '{"role":"user","content":{"type":"text","text":"basic"}}',
        '{"role":"user","content":[{"type":"text","text":42}]}',
        '{"role":"user","content":[],"channels":{"bad":false}}',
        '{"role":"assistant","content":[],"is_template":"true"}',
        '{"role":"assistant","content":[],"unrecognized":1}',
        '{"role":"assistant","role":"user","content":[]}',
        '{"role":"assistant","content":[],"tool_results":NaN}',
    ],
)
def test_never_skip_invalid_messages(tmp_path: Path, row: str) -> None:
    _snapshot(tmp_path)
    (tmp_path / "history_dev.json").write_text(
        '{"messages":[{"role":"user","content":[]},' + row + "]}"
    )
    with pytest.raises(ValueError):
        read_baseline(tmp_path, "dev")


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "directory", "oversized"])
def test_only_bounded_regular_unlinked_files(tmp_path: Path, kind: str) -> None:
    _snapshot(tmp_path)
    history = tmp_path / "history_dev.json"
    target = tmp_path / "other"
    target.write_bytes(to_json_bytes([]))
    if kind == "symlink":
        history.symlink_to(target)
    elif kind == "hardlink":
        history.hardlink_to(target)
    elif kind == "fifo":
        os.mkfifo(history)
    elif kind == "directory":
        history.mkdir()
    else:
        with history.open("wb") as stream:
            stream.truncate(1 << 30)
    with pytest.raises((OSError, ValueError)):
        read_baseline(tmp_path, "dev")


def test_detect_same_size_replacement_across_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _snapshot(tmp_path)
    (tmp_path / "history_dev.json").write_bytes(to_json_bytes([]))
    original_open = os.open

    def replace_on_open(name, *args, **kwargs):
        if name == "history_dev.json":
            session = tmp_path / "session.json"
            replacement = tmp_path / "replacement"
            replacement.write_bytes(session.read_bytes())
            replacement.replace(session)
        return original_open(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_on_open)
    with pytest.raises(ValueError, match="changed"):
        read_baseline(tmp_path, "dev")
