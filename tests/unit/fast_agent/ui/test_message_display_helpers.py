from typing import Any

import pytest
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    EmbeddedResource,
    ImageContent,
    TextContent,
    TextResourceContents,
)

from fast_agent.constants import FAST_AGENT_SAFETY_DETAILS
from fast_agent.ptc.catalog import TOOL_SOURCES_FINGERPRINT_META
from fast_agent.ptc.mentions import TOOL_DEFINITIONS_META
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.message_display_helpers import (
    _content_metadata,
    build_safety_additional_message,
    build_tool_use_additional_message,
    build_user_message_display,
    build_user_message_image_previews,
    extract_user_attachments,
    extract_user_local_image_previews,
    group_user_messages_by_sender,
    resolve_highlight_indexes,
    tool_use_requests_file_read_access,
    tool_use_requests_process_lifecycle,
    tool_use_requests_process_poll,
    tool_use_requests_shell_access,
)


class _BrokenMetadataContent:
    @property
    def meta(self) -> object:
        raise AttributeError("meta unavailable")


class _NoMetadataContent:
    pass


def _tool_use_message(
    *tool_names: str, arguments: dict[str, object] | None = None
) -> PromptMessageExtended:
    args = {"command": "pwd"} if arguments is None and len(tool_names) == 1 else (arguments or {})
    return PromptMessageExtended(
        role="assistant",
        content=[],
        stop_reason=LlmStopReason.TOOL_USE,
        tool_calls={
            str(index): CallToolRequest(
                params=CallToolRequestParams(name=tool_name, arguments=args)
            )
            for index, tool_name in enumerate(tool_names, start=1)
        },
    )


def _process_tool_use_message(action: str | None = None) -> PromptMessageExtended:
    return _tool_use_message("Process", arguments={} if action is None else {"action": action})


def _image_content(source_uri: str | None = None) -> ImageContent:
    image = ImageContent(type="image", data="ZmFrZQ==", mime_type="image/png")
    if source_uri is not None:
        image.meta = {"fast_agent_source_uri": source_uri}
    return image


@pytest.mark.parametrize(
    ("tool_names", "kwargs", "expected"),
    [
        pytest.param(("execute",), {"assume_execute_is_shell": True}, True, id="execute-assumed"),
        pytest.param(("execute",), {}, False, id="execute-without-context"),
        pytest.param(("server.execute",), {"shell_tool_name": "execute"}, True, id="explicit-name"),
        pytest.param(("bash", "read_text_file"), {}, False, id="rejects-mixed-tool-calls"),
    ],
)
def test_tool_use_requests_shell_access(
    tool_names: tuple[str, ...], kwargs: dict[str, Any], expected: bool
) -> None:
    assert tool_use_requests_shell_access(_tool_use_message(*tool_names), **kwargs) is expected


@pytest.mark.parametrize(
    ("tool_names", "kwargs", "expected"),
    [
        pytest.param(("read_text_file",), {}, True, id="read-text-file"),
        pytest.param(
            ("server.local_read",), {"read_tool_name": "local_read"}, True, id="explicit-read-name"
        ),
        pytest.param(("read_text_file", "bash"), {}, False, id="rejects-mixed-tool-calls"),
    ],
)
def test_tool_use_requests_file_read_access(
    tool_names: tuple[str, ...], kwargs: dict[str, Any], expected: bool
) -> None:
    assert tool_use_requests_file_read_access(_tool_use_message(*tool_names), **kwargs) is expected


@pytest.mark.parametrize(
    ("message", "expect_lifecycle", "expect_poll"),
    [
        pytest.param(_tool_use_message("poll_process"), True, True, id="poll-process"),
        pytest.param(_tool_use_message("terminate_process"), True, False, id="terminate-process"),
        pytest.param(_process_tool_use_message(None), True, True, id="process-default"),
        pytest.param(_process_tool_use_message("status"), True, True, id="process-status"),
        pytest.param(_process_tool_use_message("wait"), True, True, id="process-wait"),
        pytest.param(_process_tool_use_message("stop"), True, False, id="process-stop"),
        pytest.param(
            _tool_use_message("poll_process", "read_text_file"), False, False, id="mixed-tools"
        ),
    ],
)
def test_process_tool_use_classification(
    message: PromptMessageExtended, expect_lifecycle: bool, expect_poll: bool
) -> None:
    assert tool_use_requests_process_lifecycle(message) is expect_lifecycle
    assert tool_use_requests_process_poll(message) is expect_poll
    if expect_poll or not expect_lifecycle:
        assert build_tool_use_additional_message(message) is None


@pytest.mark.parametrize(
    ("message", "kwargs", "expected_plain"),
    [
        pytest.param(
            _tool_use_message("execute"),
            {"shell_access": True},
            "The assistant requested shell access",
            id="shell-access-copy",
        ),
        pytest.param(
            _tool_use_message("read_text_file"),
            {"file_read": True},
            None,
            id="single-file-read-suppressed",
        ),
        pytest.param(
            _tool_use_message("read_text_file", "read_text_file"),
            {"file_read": True},
            None,
            id="plural-file-reads-suppressed",
        ),
    ],
)
def test_build_tool_use_additional_message(
    message: PromptMessageExtended,
    kwargs: dict[str, Any],
    expected_plain: str | None,
) -> None:
    additional = build_tool_use_additional_message(message, **kwargs)
    if expected_plain is None:
        assert additional is None
    else:
        assert additional is not None
        assert additional.plain == expected_plain


@pytest.mark.parametrize(
    ("channels", "expected_plain"),
    [
        pytest.param(
            {
                FAST_AGENT_SAFETY_DETAILS: [
                    TextContent(type="text", text='{"type": "refusal", "category": "cyber"}')
                ]
            },
            "\n\nRequest refused by safety classifier (cyber).",
            id="anthropic-refusal-category",
        ),
        pytest.param(None, "\n\nRequest refused by safety classifier.", id="missing-category"),
    ],
)
def test_build_safety_additional_message(
    channels: dict[str, list[TextContent]] | None, expected_plain: str
) -> None:
    message = PromptMessageExtended(
        role="assistant",
        content=[],
        stop_reason=LlmStopReason.SAFETY,
        channels=channels,
    )
    additional = build_safety_additional_message(message)
    assert additional is not None
    assert additional.plain == expected_plain


@pytest.mark.parametrize(
    ("items", "targets", "expected"),
    [
        pytest.param(["shell", "web"], "web", [1], id="string-target"),
        pytest.param(["shell", "web"], ["web", "shell"], [0, 1], id="multiple-targets"),
        pytest.param(["shell", "web"], ["missing", "web"], [1], id="ignores-missing"),
        pytest.param(["shell", "web"], "", [], id="ignores-empty-string"),
        pytest.param(["shell", "web"], [], [], id="empty-candidate-list"),
        pytest.param(None, "shell", [], id="none-items"),
    ],
)
def test_resolve_highlight_indexes(
    items: list[str] | None, targets: str | list[str], expected: list[int]
) -> None:
    assert resolve_highlight_indexes(items, targets) == expected


def test_extract_user_attachments_includes_local_image_source_uri() -> None:
    message = PromptMessageExtended(role="user", content=[_image_content("file:///tmp/photo.png")])
    assert extract_user_attachments(message) == ["image (file:///tmp/photo.png)"]


def test_extract_user_local_image_previews_only_includes_file_sources() -> None:
    message = PromptMessageExtended(
        role="user",
        content=[
            _image_content("file:///tmp/photo.png"),
            _image_content("https://example.test/photo.png"),
            _image_content(),
        ],
    )
    previews = extract_user_local_image_previews(message)
    assert len(previews) == 1
    assert previews[0].artifact.mime_type == "image/png"
    assert previews[0].artifact.uri == "file:///tmp/photo.png"


def test_build_user_message_image_previews_combines_messages() -> None:
    previews = build_user_message_image_previews(
        [
            PromptMessageExtended(role="user", content=[_image_content("file:///tmp/one.png")]),
            PromptMessageExtended(role="user", content=[_image_content("file:///tmp/two.png")]),
        ]
    )
    assert len(previews) == 2


def test_build_user_message_display_prefers_original_text_metadata() -> None:
    text = PromptMessageExtended.model_validate(
        {"role": "user", "content": [{"type": "text", "text": "can you see"}]}
    )
    text.content[0].meta = {"fast_agent_original_text": "can you see ^file:/tmp/photo.png"}
    message = PromptMessageExtended(
        role="user", content=[text.content[0], _image_content("file:///tmp/photo.png")]
    )

    message_text, attachments = build_user_message_display([message])

    assert message_text == "can you see ^file:/tmp/photo.png"
    assert attachments == ["image (file:///tmp/photo.png)"]


def test_build_user_message_display_unwraps_hc_envelopes_only_when_headed() -> None:
    notice = "<hc>t1 probe exited (exit 0).\nRead: hc read t1</hc>"
    peer_text = '<hc from="t7 review">Review ok</hc>'
    single = PromptMessageExtended(role="user", content=[TextContent(type="text", text=peer_text)])
    multi = PromptMessageExtended(role="user", content=[TextContent(type="text", text=notice)])

    assert build_user_message_display([single])[0] == peer_text
    assert build_user_message_display([single], unwrap_hc=True)[0] == "Review ok"
    assert build_user_message_display([single, multi], unwrap_hc=True)[0] == (
        "Review ok\n\nt1 probe exited (exit 0).\nRead: hc read t1"
    )
    assert [(h, len(g)) for h, g in group_user_messages_by_sender([single, multi])] == [
        ("hc · t7 review", 1),
        ("hc · t1 exited", 1),
    ]
    assert multi.first_text() == notice


_ROSTER = TextContent(
    type="text", text="<fastagent:tool-sources>", meta={TOOL_SOURCES_FINGERPRINT_META: "abc"}
)
_DEFINITIONS = TextContent(
    type="text", text="async def fetch(): ...", meta={TOOL_DEFINITIONS_META: ["fetch"]}
)


@pytest.mark.parametrize("generated", [[], [_ROSTER], [_DEFINITIONS, _ROSTER]])
def test_build_user_message_display_shows_embedded_text_but_not_generated_blocks(
    generated: list[TextContent],
) -> None:
    resource = EmbeddedResource(
        type="resource",
        resource=TextResourceContents(uri="file:///tmp/notes.txt", text="my notes"),
    )
    message = PromptMessageExtended(role="user", content=[resource, *generated])

    message_text, attachments = build_user_message_display([message])
    assert message_text == "my notes"
    assert attachments is not None and any("file:///tmp/notes.txt" in a for a in attachments)

    grouped, _ = build_user_message_display([message, message])
    assert grouped.count("my notes") == 2
    assert "fastagent:tool-sources" not in grouped and "async def" not in grouped


def test_build_user_message_display_hides_generated_only_messages() -> None:
    message = PromptMessageExtended(role="user", content=[_DEFINITIONS, _ROSTER])
    assert build_user_message_display([message])[0] == ""


def test_mcp_events_message_grouping_and_display_text() -> None:
    from fast_agent.mcp.events_extension import EventOccurrence
    from fast_agent.mcp.events_subscriptions import (
        EVENT_MESSAGE_PREAMBLE,
        EventInboxItem,
        build_event_prompt_message,
    )
    from fast_agent.ptc.context_blocks import user_authored_text

    event_message = build_event_prompt_message(
        [
            EventInboxItem(
                "event",
                "sub123",
                "jobs",
                "job.status_changed",
                occurrence=EventOccurrence(
                    event_id="ev-1",
                    name="job.status_changed",
                    timestamp="2026-11-12T10:00:00Z",
                    data={"stage": "COMPLETED"},
                ),
            )
        ]
    )
    typed = PromptMessageExtended(role="user", content=[TextContent(type="text", text="hello")])

    assert user_authored_text(event_message.content) == ""
    grouped = group_user_messages_by_sender([typed, event_message])
    assert [(heading, len(group)) for heading, group in grouped] == [
        (None, 1),
        ("events · jobs/job.status_changed", 1),
    ]
    display_text, attachments = build_user_message_display([event_message])
    assert attachments is None
    assert EVENT_MESSAGE_PREAMBLE not in display_text
    assert 'subscription="sub123"' in display_text
    assert '"stage": "COMPLETED"' in display_text


def test_content_metadata_returns_none_without_metadata_protocol() -> None:
    assert _content_metadata(_NoMetadataContent()) is None


def test_content_metadata_does_not_swallow_broken_meta_property() -> None:
    with pytest.raises(AttributeError, match="meta unavailable"):
        _content_metadata(_BrokenMetadataContent())
