"""History review contracts for Live and ACP."""

from __future__ import annotations

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

from fast_agent.acp.command_io import render_history_turn_text
from fast_agent.constants import ANTHROPIC_SERVER_TOOLS_CHANNEL, FAST_AGENT_TOOL_METADATA
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ui.live.history_formatters import format_history_turn_markdown


@pytest.mark.parametrize("answer", ["You're evalstate.", ""])
def test_provider_tool_precedes_answer_and_has_no_empty_message(answer: str) -> None:
    turn = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="who am i?")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text=answer)] if answer else [],
            channels={
                ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                    TextContent(
                        type="text",
                        text='{"type":"mcp_tool_use","id":"mcptoolu_1","name":"hf_whoami","server_name":"huggingface_mcp","input":{}}',
                    ),
                    TextContent(
                        type="text",
                        text='{"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","is_error":false,"content":[{"type":"text","text":"evalstate"}]}',
                    ),
                ]
            },
        ),
    ]

    live, _ = format_history_turn_markdown(turn)
    acp = render_history_turn_text("demo", turn)
    for output in (live, acp):
        assert output.count("huggingface_mcp/hf_whoami") == 1
        assert "<no text>" not in output
        if answer:
            assert output.index("hf_whoami") < output.index(answer)
    assert "evalstate" in live
    assert "completed" in acp


def test_review_uses_stored_code_metadata() -> None:
    turn = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="I'll run the query.")],
            tool_calls={
                "call_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="run_query",
                        arguments={"code": "print(1)"},
                    ),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={},
            channels={
                FAST_AGENT_TOOL_METADATA: [
                    TextContent(
                        type="text",
                        text='{"call_1":{"variant":"code","code_arg":"code","language":"python"}}',
                    )
                ]
            },
        ),
    ]

    review, _ = format_history_turn_markdown(turn)
    assert "run_query" in review
    assert "```python\nprint(1)" in review
    assert "pending" in review


@pytest.mark.parametrize("commentary", [None, "Waiting for the checks."])
def test_review_user_turn_preserves_process_activity_without_empty_bubble(
    commentary: str | None,
) -> None:
    from fast_agent.commands.history_summaries import collect_user_turns
    from fast_agent.types.llm_stop_reason import LlmStopReason

    history = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="Run checks")]),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text=commentary)] if commentary else [],
            tool_calls={
                "wait_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="process", arguments={"action": "wait", "process_id": "process-1"}
                    ),
                )
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
        PromptMessageExtended(
            role="user",
            tool_results={
                "wait_1": CallToolResult(content=[TextContent(type="text", text="Checks passed")])
            },
        ),
        PromptMessageExtended(
            role="assistant", content=[TextContent(type="text", text="All checks passed.")]
        ),
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="What next?")]),
    ]
    turns = collect_user_turns(history)
    assert len(turns) == 2
    assert list(turns[0].messages) == history[:4]

    review, _ = format_history_turn_markdown(turns[0].messages)
    assert (
        review.index("process") < review.index("Checks passed") < review.index("All checks passed.")
    )
    assert "What next?" not in review
    assert "<no text>" not in review
    if commentary:
        assert review.index(commentary) < review.index("process")


def test_review_identifies_the_sender_of_worker_messages() -> None:
    def user(text: str) -> PromptMessageExtended:
        return PromptMessageExtended(role="user", content=[TextContent(type="text", text=text)])

    turn = [
        user("delegate the build"),
        PromptMessageExtended(role="assistant", content=[TextContent(type="text", text="ok")]),
        user('<hc from="t7">build is green</hc>'),
        PromptMessageExtended(role="assistant", content=[TextContent(type="text", text="done")]),
    ]

    live, _ = format_history_turn_markdown(turn)
    for output in (live, render_history_turn_text("dev", turn)):
        assert "hc · t7" in output
        assert "build is green" in output
        assert "<hc " not in output


def test_reused_tool_ids_do_not_replace_previous_results() -> None:
    turn = []
    for name in ("first", "second"):
        turn.extend(
            [
                PromptMessageExtended(
                    role="assistant",
                    content=[],
                    tool_calls={
                        "id": CallToolRequest(
                            method="tools/call", params=CallToolRequestParams(name=name)
                        )
                    },
                ),
                PromptMessageExtended(
                    role="user",
                    content=[],
                    tool_results={
                        "id": CallToolResult(
                            content=[TextContent(type="text", text=f"output of {name}")],
                            is_error=name == "second",
                        )
                    },
                ),
            ]
        )
    live, _ = format_history_turn_markdown(turn)
    assert live.index("output of first") < live.index("output of second")
    assert live.count("output of second") == 1
    acp = render_history_turn_text("demo", turn)
    assert "first (completed)" in acp
    assert "second (failed)" in acp
    assert "<no text>" not in acp


@pytest.mark.parametrize("name", ["exec_sandbox", "local_tool"])
def test_unfinished_tool_is_pending_in_live_and_acp(name: str) -> None:
    turn = [
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "id": CallToolRequest(method="tools/call", params=CallToolRequestParams(name=name))
            },
        )
    ]
    live, _ = format_history_turn_markdown(turn)
    assert "pending" in live and "✓ ok" not in live
    assert f"{name} (pending)" in render_history_turn_text("dev", turn)
