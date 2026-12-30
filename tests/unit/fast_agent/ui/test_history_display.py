import json

from mcp_types import TextContent

from fast_agent.commands.history_summaries import build_history_turn_report
from fast_agent.commands.renderers.history_markdown import render_history_turn_report_markdown
from fast_agent.constants import FAST_AGENT_TIMING, FAST_AGENT_USAGE
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.ui.live.history_formatters import format_history_overview_markdown


def test_display_history_show_includes_ttft_and_response_columns() -> None:
    history = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="world")],
            channels={
                FAST_AGENT_TIMING: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "start_time": 10.0,
                                "end_time": 10.4,
                                "duration_ms": 400,
                                "ttft_ms": 120,
                                "time_to_response_ms": 240,
                            }
                        ),
                    )
                ],
                FAST_AGENT_USAGE: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "schema": "fast-agent.usage/v2",
                                "provider_attempts": [
                                    {
                                        "provider": "openai",
                                        "usage_schema": "openai-chat",
                                        "model": "test",
                                        "prompt": {"total": 10},
                                        "completion": {"total": 8},
                                        "raw_usage": {},
                                    }
                                ],
                            }
                        ),
                    )
                ],
            },
        ),
    ]
    output = render_history_turn_report_markdown(
        build_history_turn_report(history), heading="history show"
    )
    assert "TTFT" in output
    assert "Resp" in output
    live = format_history_overview_markdown("test-agent", history)
    assert "avg ttft" in live
    assert "hello" in live and "world" in live
