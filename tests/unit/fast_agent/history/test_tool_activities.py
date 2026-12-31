import json

from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

from fast_agent.commands.history_summaries import history_tool_steps
from fast_agent.constants import (
    ANTHROPIC_ASSISTANT_RAW_CONTENT,
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    FAST_AGENT_PTC_CALLS,
)
from fast_agent.history.tool_activities import (
    message_tool_call_count,
    message_tool_counts,
    message_tool_error_count,
    remote_tool_activities,
    tool_activities_for_message,
    tool_invocation_counts,
)
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


def test_invocation_counts_ignore_duplicate_representations_and_match_dispatch_names() -> None:
    def request(name: str) -> CallToolRequest:
        return CallToolRequest(params=CallToolRequestParams(name=name))

    def ledger(*records: object) -> CallToolResult:
        return CallToolResult(content=[], meta={FAST_AGENT_PTC_CALLS: list(records)})

    request_message = PromptMessageExtended(
        role="assistant",
        content=[],
        tool_calls={
            "cell-1": request("exec_sandbox"),
            "cell-2": request("exec_sandbox"),
            "direct": request("shop__read_item"),
            "cell-1::ptc-1": request("shop__read_item"),
        },
    )
    fresh = {"id": "legacy-1", "tool": "shop__read_item", "function": "read_item"}
    results_message = PromptMessageExtended(
        role="user",
        content=[],
        tool_results={
            "direct": CallToolResult(content=[], is_error=True),
            "cell-1": ledger(
                {"id": "cell-1::ptc-1", "tool": "shop__read_item"},
                fresh,
                fresh,
                {"id": "search", "tool": "search_tools"},
                None,
            ),
            "cell-2": ledger({**fresh, "tool": "archive__read_item"}),
        },
    )

    template = PromptMessageExtended(
        role="assistant",
        content=[],
        is_template=True,
        tool_calls={"example": request("shop__read_item")},
    )

    assert tool_invocation_counts(
        [template, request_message, results_message, results_message]
    ) == {
        "exec_sandbox": 2,
        "shop__read_item": 3,
        "archive__read_item": 1,
        "search_tools": 1,
    }

    # A subsequent batch may reuse every provider call ID, even in the same turn.
    assert tool_invocation_counts([request_message, results_message] * 2) == {
        "exec_sandbox": 4,
        "shop__read_item": 6,
        "archive__read_item": 2,
        "search_tools": 2,
    }


def test_remote_tool_activities_prefer_raw_assistant_order() -> None:
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="done")],
        channels={
            ANTHROPIC_ASSISTANT_RAW_CONTENT: [
                TextContent(
                    type="text",
                    text='{"type":"mcp_tool_use","id":"mcptoolu_1","name":"hf_hub_query","server_name":"huggingface_mcp","input":{"message":"top models"}}',
                ),
                TextContent(
                    type="text",
                    text='{"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","is_error":false,"content":[{"type":"text","text":"{\\"ok\\":true}"}]}',
                ),
            ],
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(type="text", text='{"type":"mcp_tool_result","tool_use_id":"ignored"}')
            ],
        },
    )

    events = remote_tool_activities(message)

    assert [event.kind for event in events] == ["call", "result"]
    assert events[0].tool_name == "huggingface_mcp/hf_hub_query"
    assert events[0].arguments == {"message": "top models"}
    assert events[1].result is not None
    assert get_text(events[1].result.content[0]) == '{"ok":true}'
    assert message_tool_call_count(message) == 1
    assert message_tool_error_count(message) == 0


def test_remote_tool_activities_fallback_to_server_tool_channel() -> None:
    message = PromptMessageExtended(
        role="assistant",
        content=[],
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(
                    type="text",
                    text='{"type":"mcp_tool_use","id":"mcptoolu_2","name":"hf_whoami","server_name":"huggingface_mcp","input":{}}',
                ),
                TextContent(
                    type="text",
                    text='{"type":"mcp_tool_result","tool_use_id":"mcptoolu_2","is_error":true,"content":[{"type":"text","text":"forbidden"}]}',
                ),
            ]
        },
    )

    events = remote_tool_activities(message)

    assert [event.tool_name for event in events] == [
        "huggingface_mcp/hf_whoami",
        "huggingface_mcp/hf_whoami",
    ]
    assert events[1].is_error is True
    assert message_tool_call_count(message) == 1
    assert message_tool_error_count(message) == 1


def test_tool_activities_include_standard_tool_calls_and_results() -> None:
    assistant = PromptMessageExtended(
        role="assistant",
        tool_calls={
            "call_1": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="lookup", arguments={"q": "hello"}),
            )
        },
    )
    user = PromptMessageExtended(
        role="user",
        tool_results={
            "call_1": CallToolResult(
                content=[TextContent(type="text", text="world")],
                is_error=False,
            )
        },
    )

    assistant_activities = tool_activities_for_message(assistant)
    user_activities = tool_activities_for_message(user, tool_name_lookup={"call_1": "lookup"})

    assert [(item.kind, item.tool_name, item.is_remote) for item in assistant_activities] == [
        ("call", "lookup", False)
    ]
    assert [(item.kind, item.tool_name, item.is_remote) for item in user_activities] == [
        ("result", "lookup", False)
    ]


def test_mixed_tool_activities_have_contiguous_order_without_mutating_message() -> None:
    message = PromptMessageExtended(
        role="assistant",
        tool_calls={
            "local": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="lookup"),
            )
        },
        tool_results={"local": CallToolResult(content=[], is_error=True)},
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(type="text", text='{"type":"mcp_tool_use"}'),
                TextContent(
                    type="text",
                    text='{"type":"mcp_tool_use","id":"remote","name":"search","input":{"q":"hello"}}',
                ),
                TextContent(
                    type="text",
                    text='{"type":"mcp_tool_result","tool_use_id":"remote","is_error":true}',
                ),
            ]
        },
    )
    original = message.model_dump()

    activities = tool_activities_for_message(message, tool_name_lookup={"local": "lookup"})

    assert [activity.order for activity in activities] == [0, 1, 2, 3]
    assert [activity.tool_name for activity in activities] == [
        "lookup",
        "lookup",
        "search",
        "search",
    ]
    assert activities[0].arguments == {}
    assert activities[2].arguments == {"q": "hello"}
    assert activities[3].is_remote and activities[3].is_error
    assert message.model_dump() == original
    assert tool_activities_for_message(message, tool_name_lookup={"local": "lookup"}) == activities
    assert [activity.order for activity in remote_tool_activities(message)] == [1, 2]


def test_legacy_mcp_listings_are_terminal_but_resultless_calls_stay_pending() -> None:
    listing = {
        "type": "mcp_tool_use",
        "provider_tool_type": "mcp_list_tools",
        "name": "mcp_list_tools",
        "server_name": "docs",
        "id": "legacy",
    }
    blocks = [
        listing,
        {**listing, "id": "current", "status": "completed"},
        {**listing, "id": "error", "status": "failed"},
        {**listing, "id": "legacy-error", "error": {"message": "unavailable"}},
        {**listing, "id": "lookup", "provider_tool_type": "mcp_call"},
    ]
    message = PromptMessageExtended(
        role="assistant",
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [TextContent(type="text", text=json.dumps(blocks))]
        },
    )

    steps = history_tool_steps([message])[0]
    assert [(step.call.tool_use_id, step.status) for step in steps] == [
        ("legacy", "completed"),
        ("current", "completed"),
        ("error", "failed"),
        ("legacy-error", "failed"),
        ("lookup", "pending"),
    ]
    assert message_tool_counts(message) == (5, 2)


def test_count_hosted_tool_search_once_and_preserve_a_single_mcp_failure() -> None:
    blocks = [
        {
            "type": "server_tool_use",
            "provider_tool_type": "tool_search_call",
            "name": "tool_search",
        },
        {
            "type": "server_tool_use",
            "provider_tool_type": "tool_search_output",
            "name": "tool_search",
        },
        {"type": "mcp_tool_use", "name": "lookup", "id": "c", "status": "failed"},
        {"type": "mcp_tool_result", "tool_use_id": "c", "is_error": True},
    ]
    message = PromptMessageExtended(
        role="assistant",
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [TextContent(type="text", text=json.dumps(blocks))]
        },
    )
    assert message_tool_counts(message) == (2, 1)
