"""Dedicated skill tools report only what the resolved, successful read proves."""

from __future__ import annotations

import json
import logging
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams

from fast_agent import trace
from fast_agent.constants import READ_MCP_SKILL_TOOL_NAME
from fast_agent.mcp.skills_extension import ListSkillsResult
from fast_agent.skills.registry import SkillManifest
from fast_agent.tools.mcp_skills_tool import execute_mcp_skills_tool
from fast_agent.tools.skill_reader import READ_SKILL_TOOL_NAME, SkillReader
from fast_agent.types import PromptMessageExtended
from tests.unit.fast_agent.skills.test_mcp_runtime_verification import (
    _entry,
    _FakeAggregator,
    _FakeServer,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mcp_types import CallToolResult

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def _record(
    tmp_path: Path,
    name: str,
    execute: Callable[[dict[str, Any]], Awaitable[CallToolResult]],
    *requests: dict[str, Any],
) -> list[dict[str, Any]]:
    output = tmp_path / "skills.atif.jsonl"
    calls = {
        str(i): CallToolRequest(params=CallToolRequestParams(name=name, arguments=args))
        for i, args in enumerate(requests)
    }
    async with trace.capture_run(output):
        trace.model_returned(PromptMessageExtended(role="assistant", content=[], tool_calls=calls))
        for call_id, args in zip(calls, requests, strict=True):
            with trace.action(call_id, name, local=True) as receipt:
                receipt(await execute(args))

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    (actions,) = [row["step"]["actions"] for row in rows if row["type"] == "step"]
    assert [a["arguments"] for a in actions] == list(requests)
    assert all(a["name"] == name for a in actions)
    return actions


async def test_read_skill_uses_registered_manifest_not_filename(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    companion = root / "examples" / "SKILL.md"
    companion.parent.mkdir(parents=True)
    companion.write_text("example")
    manifest = SkillManifest("billing", "description", "instructions", root / "SKILL.md")
    manifest.path.write_text("instructions")
    outside = tmp_path / "SKILL.md"
    outside.write_text("not a skill")
    unreadable = root / "invalid.txt"
    unreadable.write_bytes(b"\xff")
    reader = SkillReader([manifest], logging.getLogger(__name__))

    load, example, denied, failed = await _record(
        tmp_path,
        READ_SKILL_TOOL_NAME,
        reader.execute,
        {"path": str(manifest.path)},
        {"path": str(companion)},
        {"path": str(outside)},
        {"path": str(unreadable)},
    )
    assert load["output"] == [{"type": "text", "text": "instructions"}]
    assert load["canonical"] == {
        "type": "skill_activate",
        "skill_activate": {"skill_name": "billing"},
    }
    assert example["canonical"]["skill_reference"] == {
        "skill_name": "billing",
        "path": "examples/SKILL.md",
    }
    assert denied["errored"] and "canonical" not in denied
    assert failed["errored"] and "canonical" not in failed


async def test_mcp_skill_verification_and_metadata(tmp_path: Path) -> None:
    entry, files = _entry(
        "billing",
        "---\nname: billing\ndescription: billing description\n---\n# Billing\n",
        extra={"skill://acme/billing/references/Q%26A.md": "guide"},
    )
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        resources={key: (value, "text/markdown") for key, value in files.items()},
    )
    aggregator = _FakeAggregator({"acme": server})
    target = {"server": "acme", "uri": entry.uri}
    catalog, listing, load, guide, invalid = await _record(
        tmp_path,
        READ_MCP_SKILL_TOOL_NAME,
        partial(execute_mcp_skills_tool, aggregator),
        {"server": "acme", "action": "list_skills"},
        {**target, "action": "list_files"},
        target,
        {**target, "path": "references/Q%26A.md#details"},
        {**target, "path": "../SKILL.md"},
    )
    for metadata in (catalog, listing):
        assert not metadata["errored"] and "canonical" not in metadata
    assert aggregator.mcp_skills.is_skill_active("acme", entry.uri)
    assert "# Billing" in load["output"][0]["text"]
    assert load["canonical"] == {
        "type": "skill_activate",
        "skill_activate": {"skill_name": "billing"},
    }
    assert guide["canonical"] == {
        "type": "skill_reference",
        "skill_reference": {"skill_name": "billing", "path": "references/Q&A.md"},
    }
    assert invalid["errored"] and "canonical" not in invalid


async def test_mcp_manifest_does_not_prove_activation_if_verification_fails(tmp_path: Path) -> None:
    entry, _ = _entry("billing", "advertised bytes")
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        resources={entry.uri: ("changed bytes", "text/markdown")},
    )
    aggregator = _FakeAggregator({"acme": server})
    (failed,) = await _record(
        tmp_path,
        READ_MCP_SKILL_TOOL_NAME,
        partial(execute_mcp_skills_tool, aggregator),
        {"server": "acme", "uri": entry.uri},
    )
    assert failed["errored"] and "canonical" not in failed
    assert not aggregator.mcp_skills.is_skill_active("acme", entry.uri)
