"""A warm prefix's cached packing is only a hint about mutable history."""

from __future__ import annotations

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ptc.transcript import SandboxResult
from fast_agent.session.journal.conversation import Objects
from fast_agent.session.journal.messages import MessageChecks, decode_messages, encode_messages


def _prompts(count: int) -> list[PromptMessageExtended]:
    return [
        PromptMessageExtended(role="user", content=[TextContent(text=f"prompt {i}")])
        for i in range(count)
    ]


def test_warm_capture_stages_canonical_bytes_across_appends_and_repacking() -> None:
    checks = MessageChecks()
    history = _prompts(16)
    first = checks.capture(history)
    history.extend(_prompts(3))
    appended = checks.extend(first, 16, history)

    staged = Objects()
    assert checks.capture(history, staged.put) == appended
    assert decode_messages(appended.refs, staged.data.__getitem__) == history

    # A size edit in a formerly full chunk also shifts the packing of later
    # messages. Compare the warm path with independent encoding and staging.
    block = history[9].content[0]
    assert isinstance(block, TextContent)
    block.text = "λ" * (300 * 1024)
    assert not checks.matches(appended, history)
    expected = Objects()
    refs = encode_messages(history, expected.put)
    staged = Objects()
    assert checks.capture(history, staged.put).refs == refs
    assert staged.data == expected.data
    assert refs[0] == appended.refs[0]
    assert decode_messages(refs, staged.data.__getitem__) == history


@pytest.mark.parametrize("edit", ["type", "order", "lossy"])
def test_warm_capture_checks_nested_edits_in_a_full_chunk(edit: str) -> None:
    checks = MessageChecks()
    history = _prompts(8)
    result = CallToolResult(
        content=[], structured_content={"nested": {"first": True, "last": None}}
    )
    history[2].tool_results = {"call": result}
    before = checks.capture(history)
    assert checks.matches(before, history)
    assert isinstance(result.structured_content, dict)
    nested = result.structured_content["nested"]
    assert isinstance(nested, dict)
    if edit == "lossy":
        nested["last"] = float("nan")
        assert not checks.matches(before, history)
        with pytest.raises(ValueError, match="losslessly JSON serializable"):
            checks.capture(history)
        return
    if edit == "type":
        nested["first"] = 1
    else:
        nested["first"] = nested.pop("first")
    assert not checks.matches(before, history)
    staged = Objects()
    after = checks.capture(history, staged.put)
    expected = Objects()
    assert after.refs == encode_messages(history, expected.put)
    assert after != before
    assert staged.data == expected.data


def test_warm_capture_retains_edited_sandbox_display_state() -> None:
    checks = MessageChecks()
    history = _prompts(16)
    sandbox = SandboxResult(
        content=[TextContent(text="printed\nresult")],
        section_lengths=(7, 6),
        meta={FAST_AGENT_PTC_CALLS: [{"id": "child", "tool": "lookup"}]},
    )
    sandbox.remember([("child", "old private output", None)])
    history[8].tool_results = {"call": sandbox}
    before = checks.capture(history)
    assert checks.matches(before, history)

    sandbox.remember([("child", "new private output", None)])
    assert not checks.matches(before, history)
    staged = Objects()
    after = checks.capture(history, staged.put)
    assert after.refs[0] == before.refs[0]
    assert after.refs[1] != before.refs[1]
    saved = decode_messages(after.refs, staged.data.__getitem__)
    assert saved[8].tool_results is not None
    result = saved[8].tool_results["call"]
    assert isinstance(result, SandboxResult)
    assert result.transcript["child"].text == "new private output"
