import base64
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock

import pytest
from mcp_types import (
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
    Tool,
)
from openai import AsyncOpenAI
from openai.types.responses import Response, ResponseFunctionToolCall, ResponseUsage
from pydantic import ValidationError

from fast_agent.config import (
    CodexResponsesSettings,
    OpenAISettings,
    OpenAIUserLocationSettings,
    OpenAIWebSearchSettings,
    OpenResponsesSettings,
    Settings,
)
from fast_agent.constants import (
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    OPENAI_ASSISTANT_MESSAGE_ITEMS,
    OPENAI_MCP_LIST_TOOLS_ITEMS,
    OPENAI_REASONING_ENCRYPTED,
)
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.event_progress import ProgressAction
from fast_agent.llm.provider.openai.codex_responses import (
    CODEX_RESPONSES_LITE_HEADER,
    CODEX_ROUTING_HINT_HEADER,
    CODEX_SESSION_HEADERS,
    CodexResponsesLLM,
)
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider.openai.openresponses_streaming import (
    OpenResponsesStreamingMixin,
    _OpenResponsesStreamState,
)
from fast_agent.llm.provider.openai.responses import (
    RESPONSE_INCLUDE_WEB_SEARCH_SOURCES,
    ResponsesLLM,
    _ResponsesCompletionContext,
    _ResponsesCompletionResult,
)
from fast_agent.llm.provider.openai.responses_content import ResponsesContentMixin
from fast_agent.llm.provider.openai.responses_files import ResponsesFileMixin
from fast_agent.llm.provider.openai.responses_output import ResponsesOutputMixin
from fast_agent.llm.provider.openai.responses_raw_stream import RawResponsesStream
from fast_agent.llm.provider.openai.responses_streaming import (
    ResponsesStreamingMixin,
    _tool_search_arguments_chunk,
)
from fast_agent.llm.provider.openai.responses_websocket import _AttrObjectView
from fast_agent.llm.provider.reasoning_config import reasoning_setting_from_config
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import load_messages, save_messages
from fast_agent.mcp.provider_management import (
    ProviderManagedMCPAttachment,
    ProviderManagedMCPState,
)
from fast_agent.tools.apply_patch_tool import (
    OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY,
    build_apply_patch_tool,
)
from fast_agent.types import COMMENTARY_PHASE


class _ContentHarness(ResponsesContentMixin):
    def __init__(self) -> None:
        self.logger = get_logger("test.responses.content")
        self._tool_call_id_map = {}
        self._tool_name_map = {}
        self._tool_kind_map = {}


def test_json_channel_payloads_skips_malformed_and_non_object_blocks() -> None:
    harness = _ContentHarness()

    payloads = harness._json_channel_payloads(
        [
            TextContent(type="text", text='{"type": "message", "id": "ok"}'),
            TextContent(type="text", text='["not", "an", "object"]'),
            TextContent(type="text", text="{not json"),
            TextContent(type="text", text=""),
        ],
        malformed_log_message="skip bad json",
    )

    assert payloads == [{"type": "message", "id": "ok"}]


def test_provider_reasoning_config_handles_responses_family_without_reasoning_fields() -> None:
    raw_setting, should_warn = reasoning_setting_from_config(CodexResponsesSettings())

    assert raw_setting is None
    assert should_warn is False


def test_provider_reasoning_config_prefers_openai_unified_reasoning() -> None:
    reasoning = ReasoningEffortSetting(kind="effort", value="high")
    raw_setting, should_warn = reasoning_setting_from_config(
        OpenAISettings(reasoning=reasoning, reasoning_effort="low")
    )

    assert raw_setting == reasoning
    assert should_warn is False


def test_provider_reasoning_config_warns_for_openresponses_legacy_reasoning() -> None:
    raw_setting, should_warn = reasoning_setting_from_config(
        OpenResponsesSettings(reasoning_effort="high")
    )

    assert raw_setting == "high"
    assert should_warn is True


class _FileHarness(ResponsesFileMixin):
    def __init__(self) -> None:
        self._file_id_cache: dict[str, str] = {}

    async def _upload_file_bytes(
        self, client, data, filename, mime_type, *, already_counted: bool = False
    ) -> str:
        return f"file_{len(data)}"


class _StreamingHarness(ResponsesStreamingMixin):
    def __init__(self) -> None:
        self.logger = get_logger("test.responses.streaming")
        self.name = "test"
        self._events: list[tuple[str, dict]] = []

    def _notify_tool_stream_listeners(self, event_type, payload=None) -> None:
        self._events.append((event_type, payload or {}))

    def _notify_stream_listeners(self, chunk) -> None:
        del chunk

    def _update_streaming_progress(
        self,
        content: str,
        model: str,
        estimated_tokens: int,
    ) -> int:
        del content, model
        return estimated_tokens

    def chat_turn(self) -> int:
        return 1

    @property
    def events(self) -> list[tuple[str, dict]]:
        return self._events


class _OpenResponsesStreamingHarness(OpenResponsesStreamingMixin):
    def __init__(self) -> None:
        self.logger = get_logger("test.openresponses.streaming")
        self.name = "test"
        self._events: list[tuple[str, dict]] = []

    def _notify_tool_stream_listeners(self, event_type, payload=None) -> None:
        self._events.append((event_type, payload or {}))

    def _notify_stream_listeners(self, chunk) -> None:
        del chunk

    def _update_streaming_progress(
        self,
        content: str,
        model: str,
        estimated_tokens: int,
    ) -> int:
        del content, model
        return estimated_tokens

    def chat_turn(self) -> int:
        return 1

    async def _emit_streaming_progress(
        self,
        model: str,
        new_total: int,
        type: ProgressAction = ProgressAction.STREAMING,
    ) -> None:
        del model, new_total, type

    @property
    def events(self) -> list[tuple[str, dict]]:
        return self._events


def test_openresponses_tool_use_id_from_item_returns_only_clean_provider_strings() -> None:
    harness = _OpenResponsesStreamingHarness()

    assert (
        harness._tool_use_id_from_item(
            SimpleNamespace(type="function_call", call_id=123, id="  fc_1  ")
        )
        == "fc_1"
    )
    assert (
        harness._tool_use_id_from_item(
            SimpleNamespace(type="function_call", call_id="  call_1  ", id="fc_1")
        )
        == "call_1"
    )
    assert (
        harness._tool_use_id_from_item(SimpleNamespace(type="function_call", call_id="", id=123))
        is None
    )


def test_openresponses_tool_item_classifier_ignores_non_string_types() -> None:
    harness = _OpenResponsesStreamingHarness()

    assert harness._is_tool_item(SimpleNamespace(type=123)) is False
    assert harness._is_tool_item(SimpleNamespace(type=[])) is False


def test_openresponses_tool_item_classifier_uses_known_responses_tool_types() -> None:
    harness = _OpenResponsesStreamingHarness()

    assert harness._is_tool_item(SimpleNamespace(type="function_call")) is True
    assert harness._is_tool_item(SimpleNamespace(type="custom_tool_call")) is True
    assert harness._is_tool_item(SimpleNamespace(type="mcp_call")) is True
    assert harness._is_tool_item(SimpleNamespace(type="future_provider_call")) is False


class _FakeAcloseResponse:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _FakeRawResponsesSequence:
    def __init__(self, events: list[Any]) -> None:
        self._events = list(events)
        self.response = _FakeAcloseResponse()

    def __aiter__(self):
        return self

    async def __anext__(self) -> Any:
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)


class _FakeOpenResponsesApi:
    def __init__(self, raw_stream: _FakeRawResponsesSequence) -> None:
        self.raw_stream = raw_stream
        self.create_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> _FakeRawResponsesSequence:
        self.create_calls.append(kwargs)
        return self.raw_stream

    def stream(self, **kwargs: Any) -> Any:
        self.stream_calls.append(kwargs)
        raise AssertionError("OpenResponses should not use the SDK accumulator stream path")


class _FakeOpenResponsesClient:
    def __init__(self, responses_api: _FakeOpenResponsesApi) -> None:
        self.responses = responses_api

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb


class _OpenResponsesCompletionHarness(OpenResponsesLLM):
    def __init__(self, client: _FakeOpenResponsesClient) -> None:
        settings = Settings(openresponses=OpenResponsesSettings(api_key="test-key"))
        super().__init__(
            context=Context(config=settings),
            model="openai/gpt-oss-120b",
            name="openresponses-raw-stream-test",
        )
        self._client = client
        self.seen_stream: Any | None = None

    def _responses_client(self) -> Any:
        return self._client

    async def _normalize_input_files(
        self,
        client: Any,
        input_items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        del client
        return input_items

    def _build_response_args(
        self,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list[Any] | None,
    ) -> dict[str, Any]:
        del request_params, tools
        return {
            "input": input_items,
            "model": "openai/gpt-oss-120b",
        }

    async def _process_stream(
        self,
        stream: Any,
        model: str,
        capture_filename: Any,
    ) -> tuple[Any, list[str]]:
        del model, capture_filename
        self.seen_stream = stream
        async for _event in stream:
            pass
        return await stream.get_final_response(), []


class _OutputHarness(ResponsesOutputMixin):
    def __init__(self, provider: Provider = Provider.RESPONSES) -> None:
        self.logger: Any = get_logger("test.responses.output")
        self.name = "assistant"
        self._tool_call_id_map = {}
        self._tool_name_map = {}
        self._tool_kind_map = {}
        self._provider = provider
        self.captured_usages: list[Any] = []

    @property
    def provider(self) -> Provider:
        return self._provider

    def _finalize_turn_usage(self, usage, *, requested_service_tier=None) -> None:
        usage.requested_service_tier = requested_service_tier
        self.captured_usages.append(usage)

    def _normalize_tool_ids(self, tool_use_id: str | None) -> tuple[str, str]:
        tool_use_id = tool_use_id or ""
        if tool_use_id.startswith("fc_"):
            suffix = tool_use_id[len("fc_") :]
            return tool_use_id, f"call_{suffix}"
        if tool_use_id.startswith("call_"):
            suffix = tool_use_id[len("call_") :]
            return f"fc_{suffix}", tool_use_id
        return f"fc_{tool_use_id}", f"call_{tool_use_id}"

    def set_logger(self, logger: Any) -> None:
        self.logger = logger


class _LoggerSpy:
    def __init__(self) -> None:
        self.info_calls: list[tuple[str, dict[str, Any]]] = []
        self.warning_calls: list[tuple[str, dict[str, Any]]] = []

    def info(self, message: str, **data: Any) -> None:
        self.info_calls.append((message, data))

    def warning(self, message: str, **data: Any) -> None:
        self.warning_calls.append((message, data))


def _normalize_responses_fixture_payload(payload: dict[str, Any]) -> dict[str, Any]:
    usage = payload.get("usage")
    if isinstance(usage, dict):
        input_details = usage.get("input_tokens_details")
        if isinstance(input_details, dict):
            input_details.setdefault("cache_write_tokens", 0)
    return payload


def _load_reasoning_summary_trace_response() -> Response:
    repo_root = next(
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "tests" / "support").is_dir()
    )
    trace_path = (
        repo_root
        / "tests"
        / "fixtures"
        / "llm_traces"
        / "sanitized"
        / "responses"
        / "gpt-5-4"
        / "reasoning_summary_sections"
        / "stream.jsonl"
    )
    payloads = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    response_payload = _normalize_responses_fixture_payload(payloads[-1]["response"])
    return Response.model_validate(response_payload)


def test_convert_tool_calls_serializes_apply_patch_as_custom_tool_call() -> None:
    harness = _ContentHarness()
    harness._tool_kind_map["call_patch"] = "custom"

    items = harness._convert_tool_calls(
        {
            "call_patch": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(
                    name="apply_patch",
                    arguments={
                        "input": (
                            "*** Begin Patch\n*** Add File: hello.txt\n+hello\n*** End Patch\n"
                        )
                    },
                ),
            )
        }
    )

    assert items == [
        {
            "type": "custom_tool_call",
            "call_id": "call_patch",
            "name": "apply_patch",
            "input": ("*** Begin Patch\n*** Add File: hello.txt\n+hello\n*** End Patch\n"),
        }
    ]


@pytest.mark.parametrize("call_prefix", ["call_", "opaque-"])
@pytest.mark.parametrize("provider", [Provider.RESPONSES, Provider.CODEX_RESPONSES])
@pytest.mark.parametrize("raw_input", ["  def hello():\n    print('héllo')\n\n", "", " \t\n"])
def test_custom_tool_replay_survives_history_load_into_fresh_llm(
    tmp_path: Path, call_prefix: str, provider: Provider, raw_input: str
) -> None:
    original = _build_responses_family_llm(provider)
    call_ids = [f"{call_prefix}{index}" for index in range(3)]
    response = Response.model_validate(
        {
            "id": "resp_replay",
            "object": "response",
            "created_at": 0,
            "model": "gpt-test",
            "status": "completed",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [
                {
                    "type": "custom_tool_call",
                    "id": "ctc_original",
                    "call_id": call_ids[0],
                    "name": "execute",
                    "input": raw_input,
                },
                {
                    "type": "function_call",
                    "id": "fc_same_name",
                    "call_id": call_ids[1],
                    "name": "execute",
                    "arguments": json.dumps({"input": raw_input}),
                },
                {
                    "type": "function_call",
                    "id": "fc_normal",
                    "call_id": call_ids[2],
                    "name": "echo",
                    "arguments": json.dumps({"input": "ordinary argument"}),
                },
            ],
        }
    )
    assistant = original._finalize_responses_completion(
        result=_ResponsesCompletionResult(response, [], []),
        context=_ResponsesCompletionContext("gpt-test", "sse", "gpt-test", None),
    )
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[call_ids[0]].params.arguments == {"input": raw_input}
    results = PromptMessageExtended(
        role="user",
        tool_results={
            call_id: CallToolResult(content=[TextContent(type="text", text=f"result {index}")])
            for index, call_id in enumerate(call_ids)
        },
    )
    history_path = str(tmp_path / "history.json")
    save_messages([assistant, results], history_path)
    restored = load_messages(history_path)

    fresh = _build_responses_family_llm(provider)
    assert not fresh._tool_kind_map
    assert not fresh._tool_call_id_map
    items = fresh._convert_extended_messages_to_provider(restored)

    assert len(items) == 6
    assert items[0] == {
        "type": "custom_tool_call",
        "id": "ctc_original",
        "call_id": call_ids[0],
        "name": "execute",
        "input": raw_input,
    }
    for index, (item_id, name, arguments) in enumerate(
        [
            ("fc_same_name", "execute", {"input": raw_input}),
            ("fc_normal", "echo", {"input": "ordinary argument"}),
        ],
        start=1,
    ):
        assert items[index] == {
            "type": "function_call",
            "id": item_id,
            "call_id": call_ids[index],
            "name": name,
            "arguments": json.dumps(arguments),
        }
    for index, output_type in enumerate(
        ["custom_tool_call_output", "function_call_output", "function_call_output"]
    ):
        assert items[index + 3] == {
            "type": output_type,
            "call_id": call_ids[index],
            "output": f"result {index}",
        }


@pytest.mark.parametrize("tool_name", ["execute", "apply_patch", "server.apply_patch"])
def test_legacy_tool_history_does_not_infer_custom_kind_from_input(
    tmp_path: Path, tool_name: str
) -> None:
    history = [
        PromptMessageExtended(
            role="assistant",
            tool_calls={
                "call_legacy": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name=tool_name, arguments={"input": "*** Begin Patch\n*** End Patch"}
                    ),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            tool_results={
                "call_legacy": CallToolResult(content=[TextContent(type="text", text="ok")])
            },
        ),
    ]
    history_path = str(tmp_path / "legacy.json")
    save_messages(history, history_path)
    fresh = _build_responses_family_llm(Provider.RESPONSES)

    items = fresh._convert_extended_messages_to_provider(load_messages(history_path))

    assert [item["type"] for item in items] == ["function_call", "function_call_output"]
    assert items[0]["name"] == tool_name
    assert json.loads(items[0]["arguments"]) == {"input": "*** Begin Patch\n*** End Patch"}
    assert items[1]["call_id"] == "call_legacy"


def test_convert_tool_results_serializes_apply_patch_as_custom_tool_call_output() -> None:
    harness = _ContentHarness()
    harness._tool_kind_map["call_patch"] = "custom"

    result = SimpleNamespace(content=[TextContent(type="text", text="Success")], is_error=False)
    items = harness._convert_tool_results({"call_patch": result})

    assert items == [
        {
            "type": "custom_tool_call_output",
            "call_id": "call_patch",
            "output": "Success",
        }
    ]


def test_convert_tool_results_prefers_structured_content_and_keeps_attachments() -> None:
    harness = _ContentHarness()
    image_data = base64.b64encode(b"fake-image").decode("utf-8")
    result = SimpleNamespace(
        content=[
            TextContent(type="text", text="stale summary"),
            ImageContent(type="image", data=image_data, mime_type="image/jpeg"),
        ],
        is_error=False,
    )
    result.structured_content = {"fresh": True}

    items = harness._convert_tool_results({"call_1": result})

    assert items[0]["type"] == "function_call_output"
    assert items[0]["call_id"] == "call_1"
    output = items[0]["output"]
    assert isinstance(output, list)
    assert output[0] == {"type": "input_text", "text": '{"fresh":true}'}
    assert "stale summary" not in str(output)
    assert output[1:] == [
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image_data}"}
    ]
    assert len(items) == 1


def test_convert_tool_results_resource_link_pdf_becomes_user_input_file() -> None:
    harness = _ContentHarness()
    resource = ResourceLink(
        type="resource_link",
        uri="https://example.com/report.pdf",
        mime_type="application/pdf",
        name="report.pdf",
    )
    result = SimpleNamespace(
        content=[TextContent(type="text", text="attached"), resource],
        is_error=False,
    )

    items = harness._convert_tool_results({"call_1": result})

    assert items[0]["type"] == "function_call_output"
    assert items[0]["output"] == [
        {"type": "input_text", "text": "attached"},
        {
            "type": "input_file",
            "file_url": "https://example.com/report.pdf",
        },
    ]
    assert len(items) == 1


def test_convert_tool_calls_keeps_namespaced_apply_patch_as_function_call() -> None:
    harness = _ContentHarness()
    harness._tool_kind_map["call_patch"] = "function"

    items = harness._convert_tool_calls(
        {
            "call_patch": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(
                    name="docs__apply_patch",
                    arguments={"input": "*** Begin Patch\n*** End Patch\n"},
                ),
            )
        }
    )

    assert items == [
        {
            "type": "function_call",
            "id": "fc_patch",
            "call_id": "call_patch",
            "name": "docs__apply_patch",
            "arguments": json.dumps({"input": "*** Begin Patch\n*** End Patch\n"}),
        }
    ]


def test_extract_tool_calls_tracks_custom_kind_for_history_replay() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="custom_tool_call",
                id="ctc_123",
                call_id="call_patch",
                name="apply_patch",
                input="*** Begin Patch\n*** End Patch\n",
            )
        ]
    )

    tool_calls = harness._extract_tool_calls(response)
    assert tool_calls is not None
    assert harness._tool_kind_map["call_patch"] == "custom"
    assert harness._tool_kind_map["ctc_123"] == "custom"


def test_extract_custom_tool_call_maps_apply_patch_input() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="custom_tool_call",
                id="ctc_123",
                call_id="call_patch",
                name="apply_patch",
                input=("*** Begin Patch\n*** Add File: hello.txt\n+hello\n*** End Patch\n"),
            )
        ]
    )

    tool_calls = harness._extract_tool_calls(response)
    assert tool_calls is not None
    request = tool_calls["call_patch"]
    assert request.params.name == "apply_patch"
    assert request.params.arguments == {
        "input": ("*** Begin Patch\n*** Add File: hello.txt\n+hello\n*** End Patch\n")
    }


def test_build_response_args_marks_function_tools_non_strict() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")
    tool = Tool(
        name="search",
        description="Search the connected MCP server.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "search"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=[tool],
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert tools_payload == [
        {
            "type": "function",
            "name": "search",
            "description": "Search the connected MCP server.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            "strict": False,
        }
    ]


def test_build_response_args_serializes_apply_patch_as_custom_tool() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "patch it"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=[build_apply_patch_tool()],
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert len(tools_payload) == 1

    tool_payload = tools_payload[0]
    assert tool_payload["type"] == "custom"
    assert tool_payload["name"] == "apply_patch"
    assert tool_payload["description"] == (
        "Use the `apply_patch` tool to edit files. "
        "This is a FREEFORM tool, so do not wrap the patch in JSON."
    )
    assert tool_payload["format"]["type"] == "grammar"
    assert tool_payload["format"]["syntax"] == "lark"
    assert "*** Begin Patch" in tool_payload["format"]["definition"]


def test_build_response_args_serializes_explicit_custom_tool_meta() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")
    tool = Tool.model_validate(
        {
            "name": "edit_script",
            "description": "Edit a script with a freeform patch.",
            "inputSchema": {"type": "object"},
            "_meta": {
                OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY: {
                    "type": "custom",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": "start: /.+/",
                    },
                }
            },
        },
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "patch it"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=[tool],
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert tools_payload[0] == {
        "type": "custom",
        "name": "edit_script",
        "description": "Edit a script with a freeform patch.",
        "format": {
            "type": "grammar",
            "syntax": "lark",
            "definition": "start: /.+/",
        },
    }


def test_build_response_args_ignores_non_wire_custom_tool_meta_extra() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")
    tool = Tool.model_validate(
        {
            "name": "edit_script",
            "description": "Edit a script with a freeform patch.",
            "inputSchema": {"type": "object"},
            "customMeta": {
                OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY: {
                    "type": "custom",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": "start: /.+/",
                    },
                }
            },
        },
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "patch it"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=[tool],
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert tools_payload[0]["type"] == "function"
    assert tools_payload[0]["name"] == "edit_script"


def test_record_usage_uses_harness_provider() -> None:
    harness = _OutputHarness(provider=Provider.CODEX_RESPONSES)

    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 12,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 8,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 20,
        }
    )
    harness._record_usage(usage, "gpt-5.3-codex")

    assert len(harness.captured_usages) == 1
    recorded = harness.captured_usages[0]
    assert recorded.provider == Provider.CODEX_RESPONSES


def test_codex_responses_display_model_uses_infinity_marker() -> None:
    llm = CodexResponsesLLM(provider=Provider.CODEX_RESPONSES, model="gpt-5.3-codex")

    assert llm._display_model("gpt-5.3-codex") == "∞gpt-5.3-codex"
    assert llm.default_request_params.max_tokens is None


def test_codex_responses_rejects_explicit_default_max_tokens() -> None:
    with pytest.raises(ModelConfigError, match="does not support max_tokens"):
        CodexResponsesLLM(
            provider=Provider.CODEX_RESPONSES,
            model="gpt-5.3-codex",
            request_params=RequestParams(max_tokens=32_768),
        )


def test_codex_responses_rejects_per_request_max_tokens() -> None:
    llm = CodexResponsesLLM(provider=Provider.CODEX_RESPONSES, model="gpt-5.3-codex")

    with pytest.raises(ModelConfigError, match="does not support max_tokens"):
        llm._build_response_args(
            [],
            RequestParams(model="gpt-5.3-codex", max_tokens=32_768),
            [],
        )


@pytest.mark.parametrize(
    "key",
    ["max_tokens", "maxTokens", "max_output_tokens", "maxOutputTokens"],
)
def test_codex_responses_rejects_per_request_metadata_max_tokens(key: str) -> None:
    llm = CodexResponsesLLM(provider=Provider.CODEX_RESPONSES, model="gpt-5.3-codex")

    with pytest.raises(ModelConfigError, match="request metadata"):
        llm._build_response_args(
            [],
            RequestParams(model="gpt-5.3-codex", metadata={key: 32_768}),
            [],
        )


class _FakeResponsesStream:
    def __init__(self, events: list[Any], final_response: Any) -> None:
        self._events = events
        self._final_response = final_response

    def __aiter__(self):
        self._iterator = iter(self._events)
        return self

    async def __anext__(self):
        try:
            return next(self._iterator)
        except StopIteration as exc:
            raise StopAsyncIteration from exc

    async def get_final_response(self):
        return self._final_response


def _build_responses_llm_with_web_search(
    web_search: OpenAIWebSearchSettings,
    *,
    override: bool | None = None,
) -> ResponsesLLM:
    settings = Settings(
        responses=OpenAISettings(
            api_key="test-key",
            web_search=web_search,
        )
    )
    context = Context(config=settings)
    kwargs: dict[str, Any] = {
        "context": context,
        "model": "gpt-5-mini",
        "name": "responses-web-search-test",
    }
    if override is not None:
        kwargs["web_search"] = override
    return ResponsesLLM(**kwargs)


def _build_codex_responses_llm_with_web_search(
    web_search: OpenAIWebSearchSettings | None = None,
    *,
    override: bool | None = None,
) -> CodexResponsesLLM:
    settings = Settings(
        codexresponses=CodexResponsesSettings(
            api_key="test-key",
            web_search=web_search or OpenAIWebSearchSettings(),
        )
    )
    context = Context(config=settings)
    kwargs: dict[str, Any] = {
        "context": context,
        "model": "gpt-5.3-codex",
        "name": "codex-responses-web-search-test",
    }
    if override is not None:
        kwargs["web_search"] = override
    return CodexResponsesLLM(**kwargs)


def _build_responses_family_llm(
    provider: Provider,
    *,
    model_name: str | None = None,
    configured_service_tier: Literal["fast", "flex"] | None = None,
    lite: bool = False,
) -> ResponsesLLM:
    if provider == Provider.RESPONSES:
        settings = Settings(
            responses=OpenAISettings(api_key="test-key", service_tier=configured_service_tier)
        )
        model = model_name or "gpt-5-mini"
        llm_class = ResponsesLLM
    elif provider == Provider.OPENRESPONSES:
        settings = Settings(
            openresponses=OpenResponsesSettings(
                api_key="test-key",
                service_tier=configured_service_tier,
            )
        )
        model = model_name or "gpt-5-mini"
        llm_class = OpenResponsesLLM
    elif provider == Provider.CODEX_RESPONSES:
        if configured_service_tier == "flex":
            raise AssertionError("codexresponses does not support flex service tier")
        codex_service_tier: Literal["fast"] | None = configured_service_tier
        settings = Settings(
            codexresponses=CodexResponsesSettings(
                api_key="test-key",
                service_tier=codex_service_tier,
            )
        )
        model = model_name or "gpt-5.3-codex"
        return CodexResponsesLLM(
            context=Context(config=settings),
            model=model,
            name=f"{provider.value}-service-tier-test",
            lite=lite,
        )
    else:
        raise AssertionError(f"unexpected provider: {provider}")

    context = Context(config=settings)
    return llm_class(context=context, model=model, name=f"{provider.value}-service-tier-test")


def test_responses_provider_defaults_to_websocket_preferred_transport() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")

    assert llm.configured_transport == "auto"


def test_codexresponses_provider_defaults_to_websocket_preferred_transport() -> None:
    llm = _build_responses_family_llm(Provider.CODEX_RESPONSES, model_name="gpt-5.3-codex")

    assert llm.configured_transport == "auto"


@pytest.mark.parametrize(
    "model_name", ["gpt-5.6-luna", "gpt-6-astra", "gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna"]
)
def test_codexresponses_lite_uses_internal_request_contract(model_name: str) -> None:
    llm = _build_responses_family_llm(Provider.CODEX_RESPONSES, model_name=model_name, lite=True)
    input_items = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        }
    ]
    tool = Tool(name="lookup", description="Lookup", input_schema={"type": "object"})

    args = llm._build_response_args(
        input_items,
        RequestParams(model=model_name, system_prompt="instructions"),
        [tool],
    )

    assert _routing_headers(args) == {
        CODEX_RESPONSES_LITE_HEADER: "true",
        CODEX_ROUTING_HINT_HEADER: f"model={model_name}",
    }
    assert "instructions" not in args
    assert "tools" not in args
    assert args["parallel_tool_calls"] is False
    assert args["reasoning"]["context"] == "all_turns"
    assert [item["type"] for item in args["input"]] == [
        "additional_tools",
        "message",
        "message",
    ]
    assert args["input"][0]["tools"][0]["name"] == "lookup"
    assert args["input"][1]["role"] == "developer"


def _routing_headers(args: dict[str, Any]) -> dict[str, str]:
    """Codex headers other than the per-conversation session headers."""
    return {
        name: value
        for name, value in args["extra_headers"].items()
        if name not in CODEX_SESSION_HEADERS
    }


def test_codexresponses_sends_cache_key_as_session_headers() -> None:
    """ChatGPT routes cache affinity by session-id, so it must track prompt_cache_key."""
    llm = _build_responses_family_llm(Provider.CODEX_RESPONSES, model_name="gpt-6.2-sol")
    generated = llm._build_response_args([], RequestParams(model="gpt-6.2-sol"), None)
    explicit = llm._build_response_args(
        [], RequestParams(model="gpt-6.2-sol", metadata={"prompt_cache_key": "resumed"}), None
    )

    for args in (generated, explicit):
        assert {args["extra_headers"][name] for name in CODEX_SESSION_HEADERS} == {
            args["prompt_cache_key"]
        }
    assert explicit["prompt_cache_key"] == "resumed"


def test_codexresponses_lite_fast_preserves_both_routing_headers() -> None:
    llm = _build_responses_family_llm(
        Provider.CODEX_RESPONSES,
        model_name="gpt-5.6-luna",
        lite=True,
    )

    args = llm._build_response_args(
        [],
        RequestParams(model="gpt-5.6-luna", service_tier="fast"),
        None,
    )

    assert args["service_tier"] == "priority"
    assert _routing_headers(args) == {
        CODEX_RESPONSES_LITE_HEADER: "true",
        CODEX_ROUTING_HINT_HEADER: "model=gpt-5.6-luna;tier=priority",
    }


def test_gpt_6_astra_sends_max_reasoning_to_codexresponses() -> None:
    llm = _build_responses_family_llm(
        Provider.CODEX_RESPONSES,
        model_name="gpt-6-astra",
    )
    llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="max"))

    args = llm._build_response_args(
        [],
        RequestParams(model="gpt-6-astra"),
        None,
    )

    assert args["reasoning"]["effort"] == "max"
    assert "context" not in args["reasoning"]


def test_gpt_6_astra_uses_standard_contract_through_responses_api() -> None:
    llm = _build_responses_family_llm(
        Provider.RESPONSES,
        model_name="gpt-6-astra",
    )
    llm.set_reasoning_effort(ReasoningEffortSetting(kind="effort", value="max"))

    args = llm._build_response_args(
        [],
        RequestParams(model="gpt-6-astra"),
        None,
    )

    assert args["model"] == "gpt-6-astra"
    assert args["reasoning"]["effort"] == "max"
    assert "extra_headers" not in args


def test_gpt_6_astra_codex_client_meets_minimum_version() -> None:
    payload = base64.urlsafe_b64encode(
        json.dumps(
            {
                "https://api.openai.com/auth": {
                    "chatgpt_account_id": "account-test",
                }
            }
        ).encode()
    ).decode()
    token = f"header.{payload.rstrip('=')}.signature"
    llm = CodexResponsesLLM(model="gpt-6-astra", api_key=token)

    headers = llm._build_websocket_headers()

    assert headers["User-Agent"].startswith("codex_cli_rs/0.171.0 ")


def test_codexresponses_lite_adds_per_request_websocket_metadata() -> None:
    llm = _build_responses_family_llm(
        Provider.CODEX_RESPONSES, model_name="gpt-5.6-luna", lite=True
    )
    arguments: dict[str, Any] = {"model": "gpt-5.6-luna"}

    llm._prepare_websocket_arguments(arguments)

    assert arguments["client_metadata"] == {
        "ws_request_header_x_openai_internal_codex_responses_lite": "true"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["sample.pdf", "résumé #100%.pdf", "report%20.pdf"])
async def test_codexresponses_inlines_local_pdf_without_files_api(
    tmp_path: Path, filename: str
) -> None:
    pdf_path = tmp_path / filename
    pdf_path.write_bytes(b"%PDF-1.7 sample")
    llm = _build_responses_family_llm(Provider.CODEX_RESPONSES, model_name="gpt-5.6-luna")

    normalized, changed = await llm._normalize_input_file_part(
        AsyncOpenAI(api_key="test-key"),
        {"type": "input_file", "file_url": pdf_path.as_uri()},
    )

    assert changed
    assert normalized == {
        "type": "input_file",
        "file_data": (
            f"data:application/pdf;base64,{base64.b64encode(pdf_path.read_bytes()).decode('ascii')}"
        ),
        "filename": filename,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["sample.pdf", "résumé #100%.pdf", "report%20.pdf"])
async def test_responses_uploads_local_pdf_uri(
    tmp_path: Path, filename: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / filename
    pdf_bytes = b"%PDF-1.7 sample"
    pdf_path.write_bytes(pdf_bytes)
    llm = _build_responses_family_llm(Provider.RESPONSES)
    client = AsyncOpenAI(api_key="test-key")
    create_file = AsyncMock(return_value=SimpleNamespace(id="file-local-pdf"))
    monkeypatch.setattr(client.files, "create", create_file)

    normalized, changed = await llm._normalize_input_file_part(
        client, {"type": "input_file", "file_url": pdf_path.as_uri()}
    )

    assert changed
    assert normalized == {"type": "input_file", "file_id": "file-local-pdf"}
    create_file.assert_awaited_once_with(
        file=(filename, pdf_bytes, "application/pdf"), purpose="user_data"
    )


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "nt", reason="Native drive paths are Windows-specific")
@pytest.mark.parametrize("forward_slashes", [False, True])
@pytest.mark.parametrize("provider", [Provider.RESPONSES, Provider.CODEX_RESPONSES])
async def test_responses_preserves_native_windows_file_urls(
    tmp_path: Path,
    forward_slashes: bool,
    provider: Provider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "report #100%20.pdf"
    pdf_bytes = b"%PDF-1.7 native path"
    pdf_path.write_bytes(pdf_bytes)
    path = pdf_path.as_posix() if forward_slashes else str(pdf_path)
    llm = _build_responses_family_llm(provider)
    client = AsyncOpenAI(api_key="test-key")
    create_file = AsyncMock(return_value=SimpleNamespace(id="file-native-pdf"))
    monkeypatch.setattr(client.files, "create", create_file)

    normalized, changed = await llm._normalize_input_file_part(
        client, {"type": "input_file", "file_url": f"file://{path}"}
    )

    assert changed
    if provider == Provider.CODEX_RESPONSES:
        assert normalized == {
            "type": "input_file",
            "file_data": f"data:application/pdf;base64,{base64.b64encode(pdf_bytes).decode('ascii')}",
            "filename": pdf_path.name,
        }
        create_file.assert_not_awaited()
    else:
        assert normalized == {"type": "input_file", "file_id": "file-native-pdf"}
        create_file.assert_awaited_once_with(
            file=(pdf_path.name, pdf_bytes, "application/pdf"), purpose="user_data"
        )


@pytest.mark.parametrize(
    "model_name",
    # Lite-capable models also use the standard contract unless `lite=on` is set.
    [
        "gpt-5.5",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6-sol",
    ],
)
def test_codexresponses_standard_model_omits_lite_contract(model_name: str) -> None:
    llm = _build_responses_family_llm(Provider.CODEX_RESPONSES, model_name=model_name)
    args = llm._build_response_args(
        [{"type": "message", "role": "user", "content": []}],
        RequestParams(model=model_name, system_prompt="instructions"),
        None,
    )

    assert _routing_headers(args) == {CODEX_ROUTING_HINT_HEADER: f"model={model_name}"}
    assert args["instructions"] == "instructions"
    assert args["parallel_tool_calls"] is True
    assert "client_metadata" not in args


def test_openresponses_provider_keeps_sse_transport_default() -> None:
    llm = _build_responses_family_llm(Provider.OPENRESPONSES, model_name="gpt-5-mini")

    assert llm.configured_transport == "sse"


def test_responses_transport_and_service_tier_parsers_casefold_values() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")

    assert llm._parse_service_tier(" FaSt ") == "fast"
    assert llm._resolve_transport_setting(" WebSocket ", settings=None) == "websocket"


@pytest.mark.asyncio
async def test_openresponses_raw_stream_tracks_final_response() -> None:
    final_response = SimpleNamespace(id="resp_final")
    raw_stream = _FakeRawResponsesSequence(
        [
            SimpleNamespace(type="response.created"),
            SimpleNamespace(type="response.completed", response=final_response),
        ]
    )
    wrapped_stream = RawResponsesStream(raw_stream)

    seen_event_types = [event.type async for event in wrapped_stream]

    assert seen_event_types == ["response.created", "response.completed"]
    assert await wrapped_stream.get_final_response() is final_response


@pytest.mark.asyncio
async def test_openresponses_sse_completion_uses_raw_create_stream() -> None:
    final_response = SimpleNamespace(id="resp_final")
    raw_stream = _FakeRawResponsesSequence(
        [
            SimpleNamespace(type="response.created"),
            SimpleNamespace(type="response.completed", response=final_response),
        ]
    )
    responses_api = _FakeOpenResponsesApi(raw_stream)
    llm = _OpenResponsesCompletionHarness(_FakeOpenResponsesClient(responses_api))

    response, streamed_summary, normalized_input = await llm._responses_completion_sse(
        input_items=[{"type": "message", "role": "user", "content": []}],
        request_params=RequestParams(),
        tools=None,
        model_name="openai/gpt-oss-120b",
    )

    assert response is final_response
    assert streamed_summary == []
    assert normalized_input == [{"type": "message", "role": "user", "content": []}]
    assert llm.seen_stream is not None
    assert responses_api.stream_calls == []
    assert len(responses_api.create_calls) == 1
    assert responses_api.create_calls[0]["stream"] is True


def test_openresponses_client_allows_missing_api_key() -> None:
    original = os.getenv("OPENRESPONSES_API_KEY")
    try:
        if "OPENRESPONSES_API_KEY" in os.environ:
            del os.environ["OPENRESPONSES_API_KEY"]

        llm = OpenResponsesLLM(context=Context(config=Settings()), model="openai/gpt-oss-120b")

        assert llm._api_key() == ""
        assert isinstance(llm._responses_client(), AsyncOpenAI)
    finally:
        if original is None:
            if "OPENRESPONSES_API_KEY" in os.environ:
                del os.environ["OPENRESPONSES_API_KEY"]
        else:
            os.environ["OPENRESPONSES_API_KEY"] = original


def test_openresponses_client_preserves_explicit_empty_api_key() -> None:
    llm = OpenResponsesLLM(
        context=Context(config=Settings()),
        model="openai/gpt-oss-120b",
        api_key="",
    )

    assert llm._api_key() == ""
    assert isinstance(llm._responses_client(), AsyncOpenAI)


def test_openresponses_sampling_overrides_route_non_responses_fields_to_extra_body() -> None:
    llm = OpenResponsesLLM(
        context=Context(config=Settings()),
        model="openai/gpt-oss-120b",
    )

    args = llm._build_response_args(
        [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        RequestParams(top_k=40, min_p=0.05),
        None,
    )

    assert "top_k" not in args
    assert "min_p" not in args
    extra_body = args.get("extra_body")
    assert isinstance(extra_body, dict)
    assert extra_body["top_k"] == 40
    assert extra_body["min_p"] == 0.05


def test_explicit_responses_transport_override_is_preserved() -> None:
    settings = Settings(responses=OpenAISettings(api_key="test-key", transport="sse"))
    context = Context(config=settings)

    llm = ResponsesLLM(context=context, model="gpt-5.4", name="responses-explicit-sse")

    assert llm.configured_transport == "sse"


def test_openai_web_search_domain_allowlist_limit() -> None:
    domains = [f"domain-{index}.example.com" for index in range(101)]
    with pytest.raises(ValidationError):
        OpenAIWebSearchSettings(enabled=True, allowed_domains=domains)


def test_convert_content_parts_text_and_image():
    harness = _ContentHarness()
    image_data = base64.b64encode(b"image-bytes").decode("ascii")

    parts = harness._convert_content_parts(
        [
            TextContent(type="text", text="Hello"),
            ImageContent(type="image", data=image_data, mime_type="image/png"),
        ],
        role="user",
    )

    assert parts[0] == {"type": "input_text", "text": "Hello"}
    assert parts[1]["type"] == "input_image"
    assert parts[1]["image_url"].startswith("data:image/png;base64,")


def test_convert_content_parts_embedded_text_resource_inlines_as_input_text():
    harness = _ContentHarness()
    resource = EmbeddedResource(
        type="resource",
        resource=TextResourceContents(
            uri="file:///tmp/example.py",
            mime_type="text/x-python",
            text="print('hello')",
        ),
    )

    parts = harness._convert_content_parts([resource], role="user")

    assert parts == [
        {
            "type": "input_text",
            "text": (
                '<fastagent:file title="example.py" mimetype="text/x-python">\n'
                "print('hello')\n"
                "</fastagent:file>"
            ),
        }
    ]


def test_convert_content_parts_office_resource_stays_as_input_file():
    harness = _ContentHarness()
    docx_data = base64.b64encode(b"PK\x03\x04docx-bytes").decode("ascii")
    resource = EmbeddedResource(
        type="resource",
        resource=BlobResourceContents(
            uri="file:///tmp/example.docx",
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            blob=docx_data,
        ),
    )

    parts = harness._convert_content_parts([resource], role="user")

    assert parts == [
        {
            "type": "input_file",
            "file_data": docx_data,
            "filename": "example.docx",
        }
    ]


def test_convert_content_parts_image_resource_link_uses_remote_input_image():
    harness = _ContentHarness()
    resource = ResourceLink(
        type="resource_link",
        uri="https://example.com/image.png",
        mime_type="image/png",
        name="image.png",
    )

    parts = harness._convert_content_parts([resource], role="user")

    assert parts == [
        {
            "type": "input_image",
            "image_url": "https://example.com/image.png",
        }
    ]


@pytest.mark.asyncio
async def test_normalize_input_file_data_to_file_id():
    harness = _FileHarness()
    client = AsyncOpenAI(api_key="test")
    file_bytes = b"%PDF-1.4 dummy"
    file_data = base64.b64encode(file_bytes).decode("ascii")

    input_items = [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Summarize"},
                {"type": "input_file", "file_data": file_data, "filename": "sample.pdf"},
            ],
        }
    ]

    normalized = await harness._normalize_input_files(client, input_items)
    content = normalized[0]["content"]
    assert content[0] == {"type": "input_text", "text": "Summarize"}
    assert content[1] == {"type": "input_file", "file_id": f"file_{len(file_bytes)}"}


@pytest.mark.asyncio
async def test_normalize_input_image_file_url(tmp_path):
    harness = _FileHarness()
    client = AsyncOpenAI(api_key="test")
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    input_items = [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": f"file://{image_path}"},
            ],
        }
    ]

    normalized = await harness._normalize_input_files(client, input_items)
    content = normalized[0]["content"]
    assert content[0] == {"type": "input_image", "file_id": f"file_{len(image_path.read_bytes())}"}


@pytest.mark.asyncio
async def test_normalize_tool_output_input_file_data_to_file_id():
    harness = _FileHarness()
    client = AsyncOpenAI(api_key="test")
    file_bytes = b"%PDF-1.4 dummy"
    file_data = base64.b64encode(file_bytes).decode("ascii")

    input_items = [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_text", "text": "attached"},
                {"type": "input_file", "file_data": file_data, "filename": "sample.pdf"},
            ],
        }
    ]

    normalized = await harness._normalize_input_files(client, input_items)

    assert normalized[0]["output"] == [
        {"type": "input_text", "text": "attached"},
        {"type": "input_file", "file_id": f"file_{len(file_bytes)}"},
    ]


def test_tool_fallback_notifications():
    harness = _StreamingHarness()
    tool_call = ResponseFunctionToolCall(
        arguments="{}",
        call_id="call_123",
        name="weather",
        type="function_call",
    )

    harness._emit_tool_notification_fallback([tool_call], set(), model="gpt-test")

    events = harness.events
    assert [event for event, _payload in events] == ["start", "stop"]
    assert events[0][1]["tool_use_id"] == "call_123"
    assert events[0][1]["tool_name"] == "weather"


def test_tool_fallback_notifications_for_custom_tool_call() -> None:
    harness = _StreamingHarness()
    tool_call = SimpleNamespace(
        call_id="call_patch",
        name="apply_patch",
        type="custom_tool_call",
    )

    harness._emit_tool_notification_fallback([tool_call], set(), model="gpt-test")

    events = harness.events
    assert [event for event, _payload in events] == ["start", "stop"]
    assert events[0][1]["tool_use_id"] == "call_patch"
    assert events[0][1]["tool_name"] == "apply_patch"


def test_dedupes_duplicate_reasoning_ids():
    harness = _ContentHarness()
    payload = {
        "schema": "fast-agent.openai-responses.reasoning-replay",
        "version": 1,
        "item": {
            "type": "reasoning",
            "id": "rs_dup",
            "summary": [],
            "encrypted_content": "abc",
        },
    }
    reasoning_block = TextContent(type="text", text=json.dumps(payload))
    channels = {OPENAI_REASONING_ENCRYPTED: [reasoning_block]}

    messages = [
        PromptMessageExtended(role="assistant", content=[], channels=channels),
        PromptMessageExtended(role="assistant", content=[], channels=channels),
    ]

    items = harness._convert_extended_messages_to_provider(messages)
    reasoning_items = [item for item in items if item.get("type") == "reasoning"]
    assert len(reasoning_items) == 1


def test_encrypted_reasoning_replay_preserves_raw_summary_and_omits_status() -> None:
    output_harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="reasoning",
                id="rs_123",
                status="completed",
                summary=[SimpleNamespace(type="summary_text", text="Checked the arithmetic.")],
                content=None,
                encrypted_content="encrypted-reasoning",
            )
        ]
    )

    blocks = output_harness._extract_encrypted_reasoning(response)
    assert len(blocks) == 1
    assert isinstance(blocks[0], TextContent)
    persisted = json.loads(blocks[0].text)
    assert persisted == {
        "schema": "fast-agent.openai-responses.reasoning-replay",
        "version": 1,
        "item": {
            "type": "reasoning",
            "id": "rs_123",
            "summary": [
                {
                    "type": "summary_text",
                    "text": "Checked the arithmetic.",
                }
            ],
            "encrypted_content": "encrypted-reasoning",
        },
    }
    message = PromptMessageExtended(
        role="assistant",
        content=[],
        channels={OPENAI_REASONING_ENCRYPTED: blocks},
    )
    items = _ContentHarness()._convert_extended_messages_to_provider([message])

    assert items == [
        {
            "type": "reasoning",
            "id": "rs_123",
            "summary": [
                {
                    "type": "summary_text",
                    "text": "Checked the arithmetic.",
                }
            ],
            "encrypted_content": "encrypted-reasoning",
        }
    ]


def test_extract_raw_assistant_message_items_preserves_phase_metadata() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                id="msg_123",
                role="assistant",
                status="completed",
                phase="commentary",
                content=[SimpleNamespace(type="output_text", text="Let me inspect that first.")],
            )
        ]
    )

    raw_items, message_phase = harness._extract_raw_assistant_message_items(response)

    assert message_phase == COMMENTARY_PHASE
    assert len(raw_items) == 1
    assert isinstance(raw_items[0], TextContent)
    payload = json.loads(raw_items[0].text)
    assert payload["type"] == "message"
    assert payload["phase"] == "commentary"
    assert payload["content"][0]["text"] == "Let me inspect that first."


def test_extract_raw_assistant_message_items_preserves_unphased_messages() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                id="msg_123",
                role="assistant",
                status="completed",
                content=[SimpleNamespace(type="output_text", text="Checking the repo.")],
            )
        ]
    )

    raw_items, message_phase = harness._extract_raw_assistant_message_items(response)

    assert message_phase is None
    assert len(raw_items) == 1
    assert isinstance(raw_items[0], TextContent)
    payload = json.loads(raw_items[0].text)
    assert payload["type"] == "message"
    assert "phase" not in payload
    assert payload["content"][0]["text"] == "Checking the repo."


def test_extract_raw_assistant_message_items_keeps_mixed_phase_items() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="message",
                id="msg_123",
                role="assistant",
                status="completed",
                phase="commentary",
                content=[SimpleNamespace(type="output_text", text="Checking the repo.")],
            ),
            SimpleNamespace(
                type="message",
                id="msg_124",
                role="assistant",
                status="completed",
                content=[SimpleNamespace(type="output_text", text="Running commands.")],
            ),
        ]
    )

    raw_items, message_phase = harness._extract_raw_assistant_message_items(response)

    assert message_phase is None
    assert len(raw_items) == 2
    assert isinstance(raw_items[0], TextContent)
    assert isinstance(raw_items[1], TextContent)
    first_payload = json.loads(raw_items[0].text)
    second_payload = json.loads(raw_items[1].text)
    assert first_payload["phase"] == "commentary"
    assert "phase" not in second_payload


def test_convert_extended_messages_to_provider_includes_assistant_phase() -> None:
    harness = _ContentHarness()
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="Working through the plan")],
        phase=COMMENTARY_PHASE,
    )

    items = harness._convert_extended_messages_to_provider([message])

    assert items == [
        {
            "type": "message",
            "role": "assistant",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Working through the plan"}],
        }
    ]


def test_convert_extended_messages_to_provider_uses_raw_assistant_items_channel() -> None:
    harness = _ContentHarness()
    raw_item = {
        "type": "message",
        "id": "msg_123",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": "Final answer"}],
    }
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="Final answer")],
        channels={
            OPENAI_ASSISTANT_MESSAGE_ITEMS: [TextContent(type="text", text=json.dumps(raw_item))]
        },
    )

    items = harness._convert_extended_messages_to_provider([message])

    assert items == [raw_item]


def test_convert_extended_messages_to_provider_uses_raw_mcp_list_tools_items_channel() -> None:
    harness = _ContentHarness()
    raw_item = {
        "type": "mcp_list_tools",
        "id": "mcpl_123",
        "server_label": "huggingface",
        "tools": [{"name": "hf_whoami", "description": "Who am I?"}],
    }
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="Final answer")],
        channels={
            OPENAI_MCP_LIST_TOOLS_ITEMS: [TextContent(type="text", text=json.dumps(raw_item))]
        },
    )

    items = harness._convert_extended_messages_to_provider([message])

    assert items == [
        raw_item,
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Final answer"}],
        },
    ]


def test_extract_reasoning_summary_trims_streamed_fallback() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(output=[])

    blocks = harness._extract_reasoning_summary(
        response,
        ["Inspecting interactive prompt for error handling", "\n\n"],
    )

    assert len(blocks) == 1
    assert isinstance(blocks[0], TextContent)
    assert blocks[0].text == "Inspecting interactive prompt for error handling"


def test_extract_reasoning_summary_omits_whitespace_only_streamed_fallback() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(output=[])

    blocks = harness._extract_reasoning_summary(response, ["\n", "   ", "\t"])

    assert blocks == []


def test_extract_reasoning_summary_drops_placeholder_only_parts() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[
                    SimpleNamespace(text="**Plan**\n\ndone"),
                    SimpleNamespace(text="**Checking tests**\n\n<!-- -->"),
                ],
            )
        ]
    )

    blocks = harness._extract_reasoning_summary(response, [])

    assert len(blocks) == 1
    assert isinstance(blocks[0], TextContent)
    assert blocks[0].text == "**Plan**\n\ndone"


def test_extract_reasoning_summary_preserves_literal_placeholder_in_prose() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[SimpleNamespace(text="Use `<!-- -->` in JSX.")],
            )
        ]
    )

    blocks = harness._extract_reasoning_summary(response, [])

    assert len(blocks) == 1
    assert isinstance(blocks[0], TextContent)
    assert blocks[0].text == "Use `<!-- -->` in JSX."


def test_extract_reasoning_summary_preserves_markdown_heading_paragraph_breaks() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="reasoning",
                summary=[
                    SimpleNamespace(
                        text=(
                            "**Deciding on naming and implementation**\n\n"
                            "I think I should prepare an implementation checklist, "
                            "needing just one or two from them."
                        )
                    ),
                    SimpleNamespace(
                        text=(
                            "**Identifying key decisions**\n\n"
                            "I think I should emphasize that there are really only "
                            "three decisions to make."
                        )
                    ),
                ],
            )
        ]
    )

    blocks = harness._extract_reasoning_summary(response, [])

    assert len(blocks) == 1
    assert isinstance(blocks[0], TextContent)
    assert (
        blocks[0].text == "**Deciding on naming and implementation**\n\n"
        "I think I should prepare an implementation checklist, "
        "needing just one or two from them.\n\n"
        "**Identifying key decisions**\n\n"
        "I think I should emphasize that there are really only "
        "three decisions to make."
    )


def test_extract_reasoning_summary_from_trace_preserves_section_breaks() -> None:
    harness = _OutputHarness()
    response = _load_reasoning_summary_trace_response()

    blocks = harness._extract_reasoning_summary(response, [])

    assert len(blocks) == 1
    assert isinstance(blocks[0], TextContent)
    assert (
        "needing just one or two from them.\n\n"
        "**Identifying key decisions**\n\n"
        "I think I should emphasize that there are really only "
        "three decisions to make; the others are already determined by the plan."
    ) in blocks[0].text


def test_responses_tool_use_id_prefers_call_id_when_available():
    """
    Responses streaming emits tool_use_id=call_id; tool execution must use the same
    identifier to avoid duplicated tool cards in ACP clients.
    """
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                id="fc_123",
                call_id="call_123",
                name="weather",
                arguments="{}",
            )
        ]
    )

    tool_calls = harness._extract_tool_calls(response)
    assert tool_calls is not None
    assert list(tool_calls.keys()) == ["call_123"]
    assert harness._tool_call_id_map["call_123"] == "call_123"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ('{"city":"London"', "incomplete or invalid JSON"),
        ('{"city":"London"} trailing', "incomplete or invalid JSON"),
        ('["London"]', "arguments must be a JSON object"),
        ('"London"', "arguments must be a JSON object"),
        ("", "did not return JSON arguments"),
        (None, "did not return JSON arguments"),
    ],
)
def test_responses_rejects_invalid_final_tool_arguments(
    arguments: str | None,
    message: str,
) -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                id="fc_123",
                call_id="call_123",
                name="weather",
                arguments=arguments,
            )
        ]
    )

    with pytest.raises(RuntimeError, match=message):
        harness._extract_tool_calls(response)


def test_responses_tool_use_id_falls_back_to_item_id_when_call_id_missing():
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                id="fc_456",
                call_id=None,
                name="weather",
                arguments="{}",
            )
        ]
    )

    tool_calls = harness._extract_tool_calls(response)
    assert tool_calls is not None
    assert list(tool_calls.keys()) == ["fc_456"]
    assert harness._tool_call_id_map["fc_456"] == "call_456"


def test_responses_tool_use_id_ignores_invalid_provider_ids_when_extracting_calls():
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                id="  fc_456  ",
                call_id=123,
                name=object(),
                arguments="{}",
            )
        ]
    )

    tool_calls = harness._extract_tool_calls(response)

    assert tool_calls is not None
    assert list(tool_calls.keys()) == ["fc_456"]
    assert harness._tool_call_id_map["fc_456"] == "call_456"
    assert harness._tool_name_map["fc_456"] == "tool"


def test_responses_filters_duplicate_tool_calls_across_turns():
    harness = _OutputHarness()

    first_response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                id="fc_123",
                call_id="call_123",
                name="weather",
                arguments="{}",
            )
        ]
    )
    second_response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call",
                id="fc_123",
                call_id="call_123",
                name="weather",
                arguments="{}",
            ),
            SimpleNamespace(
                type="function_call",
                id="fc_456",
                call_id="call_456",
                name="stocks",
                arguments="{}",
            ),
        ]
    )

    first_tool_calls = harness._extract_tool_calls(first_response)
    assert first_tool_calls is not None
    assert list(first_tool_calls.keys()) == ["call_123"]
    assert harness._consume_tool_call_diagnostics() is None

    second_tool_calls = harness._extract_tool_calls(second_response)
    assert second_tool_calls is not None
    assert list(second_tool_calls.keys()) == ["call_456"]

    diagnostics = harness._consume_tool_call_diagnostics()
    assert diagnostics is not None
    assert diagnostics["kind"] == "duplicate_tool_calls_filtered"
    assert diagnostics["duplicate_count"] == 1
    assert diagnostics["duplicate_tool_call_ids"] == ["call_123"]
    assert diagnostics["raw_function_call_count"] == 2
    assert diagnostics["new_function_call_count"] == 1

    assert harness._consume_tool_call_diagnostics() is None


def test_responses_duplicate_tool_calls_emit_stop_progress_events() -> None:
    harness = _OutputHarness()
    logger_spy = _LoggerSpy()
    harness.set_logger(logger_spy)

    first_response = SimpleNamespace(
        model="gpt-test",
        output=[
            SimpleNamespace(
                type="function_call",
                id="fc_123",
                call_id="call_123",
                name="execute",
                arguments="{}",
            )
        ],
    )
    duplicate_response = SimpleNamespace(
        model="gpt-test",
        output=[
            SimpleNamespace(
                type="function_call",
                id="fc_123",
                call_id="call_123",
                name="execute",
                arguments="{}",
            )
        ],
    )

    harness._extract_tool_calls(first_response)
    harness._extract_tool_calls(duplicate_response)

    stop_events = [
        data
        for message, data in logger_spy.info_calls
        if message == "Filtered duplicate Responses tool call"
    ]
    assert len(stop_events) == 1
    event_data = stop_events[0].get("data", {})
    assert event_data.get("progress_action") == ProgressAction.CALLING_TOOL
    assert event_data.get("tool_event") == "stop"
    assert event_data.get("tool_terminal") is True
    assert event_data.get("tool_use_id") == "call_123"


def test_build_response_args_includes_openai_web_search_tool() -> None:
    llm = _build_responses_llm_with_web_search(
        OpenAIWebSearchSettings(
            enabled=True,
            allowed_domains=["openai.com"],
            external_web_access=False,
            search_context_size="high",
            user_location=OpenAIUserLocationSettings(
                city="Minneapolis",
                region="Minnesota",
                country="US",
                timezone="America/Chicago",
            ),
        )
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "latest news"}],
            }
        ],
        request_params=RequestParams(model="gpt-5-mini"),
        tools=None,
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert len(tools_payload) == 1

    web_tool = tools_payload[0]
    assert web_tool["type"] == "web_search"
    assert web_tool["filters"]["allowed_domains"] == ["openai.com"]
    assert web_tool["external_web_access"] is False
    assert web_tool["search_context_size"] == "high"
    assert web_tool["user_location"]["timezone"] == "America/Chicago"

    include_payload = args.get("include")
    assert isinstance(include_payload, list)
    assert RESPONSE_INCLUDE_WEB_SEARCH_SOURCES in include_payload


def test_build_response_args_includes_provider_managed_mcp_tools() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")
    llm.set_provider_managed_mcp_state(
        ProviderManagedMCPState(
            attachments=(
                ProviderManagedMCPAttachment(
                    server_name="stripe",
                    server_description="Stripe official MCP",
                    server_url="https://mcp.stripe.com",
                    access_token="token-123",
                ),
            ),
            tool_allowlists={"stripe": ("create_payment_link",)},
        )
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "create a payment link"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=None,
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert tools_payload == [
        {
            "type": "mcp",
            "server_label": "stripe",
            "server_description": "Stripe official MCP",
            "server_url": "https://mcp.stripe.com",
            "require_approval": "never",
            "authorization": "token-123",
            "allowed_tools": ["create_payment_link"],
        }
    ]


def test_build_response_args_adds_tool_search_for_deferred_provider_managed_mcp_tools() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")
    llm.set_provider_managed_mcp_state(
        ProviderManagedMCPState(
            attachments=(
                ProviderManagedMCPAttachment(
                    server_name="stripe",
                    server_description="Stripe official MCP",
                    server_url="https://mcp.stripe.com",
                    access_token="token-123",
                    defer_loading=True,
                ),
            ),
            tool_allowlists={"stripe": ("create_payment_link",)},
        )
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "create a payment link"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=None,
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert tools_payload == [
        {
            "type": "mcp",
            "server_label": "stripe",
            "server_description": "Stripe official MCP",
            "server_url": "https://mcp.stripe.com",
            "require_approval": "never",
            "authorization": "token-123",
            "allowed_tools": ["create_payment_link"],
            "defer_loading": True,
        },
        {
            "type": "tool_search",
            "execution": "server",
        },
    ]


def test_build_response_args_includes_provider_managed_connectors() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")
    llm.set_provider_managed_mcp_state(
        ProviderManagedMCPState(
            attachments=(
                ProviderManagedMCPAttachment(
                    server_name="dropbox",
                    server_description="Dropbox connector",
                    connector_id="connector_dropbox",
                    access_token="token-123",
                ),
            ),
            tool_allowlists={"dropbox": ("search_dropbox",)},
        )
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "find the quarterly plan"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=None,
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert tools_payload == [
        {
            "type": "mcp",
            "server_label": "dropbox",
            "server_description": "Dropbox connector",
            "connector_id": "connector_dropbox",
            "require_approval": "never",
            "authorization": "token-123",
            "allowed_tools": ["search_dropbox"],
        }
    ]


def test_build_response_args_adds_tool_search_for_deferred_provider_managed_connectors() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES, model_name="gpt-5.4")
    llm.set_provider_managed_mcp_state(
        ProviderManagedMCPState(
            attachments=(
                ProviderManagedMCPAttachment(
                    server_name="dropbox",
                    server_description="Dropbox connector",
                    connector_id="connector_dropbox",
                    access_token="token-123",
                    defer_loading=True,
                ),
            ),
        )
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "find the quarterly plan"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.4"),
        tools=None,
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert tools_payload == [
        {
            "type": "mcp",
            "server_label": "dropbox",
            "server_description": "Dropbox connector",
            "connector_id": "connector_dropbox",
            "require_approval": "never",
            "authorization": "token-123",
            "defer_loading": True,
        },
        {
            "type": "tool_search",
            "execution": "server",
        },
    ]


@pytest.mark.parametrize(
    ("service_tier", "wire_value"),
    [("fast", "priority"), ("flex", "flex")],
)
def test_build_response_args_maps_service_tier_values(
    service_tier: Literal["fast", "flex"],
    wire_value: str,
) -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES)

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            }
        ],
        request_params=RequestParams(model="gpt-5-mini", service_tier=service_tier),
        tools=None,
    )

    assert args["service_tier"] == wire_value


@pytest.mark.parametrize(
    ("model_name", "service_tier", "expected_wire", "expected_hint"),
    [
        ("gpt-5.3-codex", None, None, "model=gpt-5.3-codex"),
        ("gpt-5.3-codex", "fast", "priority", "model=gpt-5.3-codex;tier=priority"),
        ("gpt-6.2-sol", "ultrafast", "ultrafast", "model=gpt-6.2-sol;tier=ultrafast"),
    ],
)
def test_codexresponses_request_adds_routing_hint(
    model_name: str,
    service_tier: Literal["fast", "ultrafast"] | None,
    expected_wire: str | None,
    expected_hint: str,
) -> None:
    llm = _build_responses_family_llm(
        Provider.CODEX_RESPONSES,
        model_name=model_name,
    )
    params = RequestParams(model=model_name)
    if service_tier is not None:
        params.service_tier = service_tier

    args = llm._build_response_args([], params, None)

    assert args["extra_headers"][CODEX_ROUTING_HINT_HEADER] == expected_hint
    if expected_wire is None:
        assert "service_tier" not in args
    else:
        assert args["service_tier"] == expected_wire


def test_codexresponses_routing_hint_overrides_configured_header_case_insensitively() -> None:
    llm = _build_responses_family_llm(
        Provider.CODEX_RESPONSES,
        model_name="gpt-5.3-codex",
    )

    args = llm._build_response_args(
        [],
        RequestParams(
            model="gpt-5.3-codex",
            metadata={"extra_headers": {"X-Codex-Routing-Hint": "stale"}},
        ),
        None,
    )

    assert _routing_headers(args) == {CODEX_ROUTING_HINT_HEADER: "model=gpt-5.3-codex"}


def test_build_response_args_omits_service_tier_when_unset() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES)

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            }
        ],
        request_params=RequestParams(model="gpt-5-mini"),
        tools=None,
    )

    assert "service_tier" not in args


def test_codexresponses_settings_reject_flex_service_tier() -> None:
    with pytest.raises(ValidationError):
        CodexResponsesSettings.model_validate({"api_key": "test-key", "service_tier": "flex"})


@pytest.mark.parametrize(
    ("provider", "expected_tiers"),
    [
        (Provider.RESPONSES, ("fast", "flex")),
        (Provider.CODEX_RESPONSES, ("fast",)),
    ],
)
def test_responses_family_llms_report_service_tier_support(
    provider: Provider,
    expected_tiers: tuple[str, ...],
) -> None:
    llm = _build_responses_family_llm(provider)

    assert llm.service_tier_supported is True
    assert llm.available_service_tiers == expected_tiers
    assert llm.service_tier is None


def test_openresponses_llm_hides_interactive_provider_controls() -> None:
    llm = _build_responses_family_llm(
        Provider.OPENRESPONSES,
        model_name="unsloth/Qwen3.5-9B-GGUF",
    )

    assert llm.service_tier_supported is False
    assert llm.web_search_supported is False
    assert llm.service_tier is None


def test_responses_llm_set_service_tier_updates_live_state() -> None:
    llm = _build_responses_family_llm(Provider.RESPONSES)

    llm.set_service_tier("fast")
    assert llm.service_tier == "fast"

    llm.set_service_tier(None)
    assert llm.service_tier is None


def test_codexresponses_set_service_tier_rejects_flex() -> None:
    llm = _build_responses_family_llm(Provider.CODEX_RESPONSES)

    with pytest.raises(ValueError, match="standard"):
        llm.set_service_tier("flex")


def test_codexresponses_model_without_fast_metadata_hides_service_tier() -> None:
    llm = CodexResponsesLLM(
        provider=Provider.CODEX_RESPONSES,
        model="o3",
        transport="sse",
    )

    assert llm.available_service_tiers == ()
    assert llm.service_tier_supported is False
    with pytest.raises(ValueError, match="standard"):
        llm.set_service_tier("fast")


def test_responses_chatgpt_model_reports_fast_only_service_tier() -> None:
    llm = _build_responses_family_llm(
        Provider.RESPONSES,
        model_name="gpt-5.3-chat-latest",
    )

    assert llm.available_service_tiers == ("fast",)


def test_responses_chatgpt_model_rejects_flex_service_tier() -> None:
    llm = _build_responses_family_llm(
        Provider.RESPONSES,
        model_name="gpt-5.3-chat-latest",
    )

    with pytest.raises(ValueError, match="standard"):
        llm.set_service_tier("flex")


@pytest.mark.parametrize(
    ("provider", "configured_service_tier", "expected_wire_value"),
    [
        (Provider.RESPONSES, "fast", "priority"),
        (Provider.OPENRESPONSES, "flex", "flex"),
        (Provider.CODEX_RESPONSES, "fast", "priority"),
    ],
)
def test_configured_service_tier_defaults_apply_for_responses_family(
    provider: Provider,
    configured_service_tier: Literal["fast", "flex"],
    expected_wire_value: str,
) -> None:
    llm = _build_responses_family_llm(
        provider,
        configured_service_tier=configured_service_tier,
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            }
        ],
        request_params=RequestParams(model=llm.default_request_params.model),
        tools=None,
    )

    assert llm.default_request_params.service_tier == configured_service_tier
    assert args["service_tier"] == expected_wire_value


def test_request_service_tier_overrides_configured_default() -> None:
    llm = _build_responses_family_llm(
        Provider.RESPONSES,
        configured_service_tier="fast",
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            }
        ],
        request_params=RequestParams(model="gpt-5-mini", service_tier="flex"),
        tools=None,
    )

    assert args["service_tier"] == "flex"


@pytest.mark.parametrize("include_null_details", [False, True])
def test_openresponses_records_usage_without_token_details(include_null_details: bool) -> None:
    llm = OpenResponsesLLM(context=Context(config=Settings()), model="local-model")
    payload: dict[str, object] = {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
    }
    if include_null_details:
        payload.update(input_tokens_details=None, output_tokens_details=None)
    # The SDK constructs compatible server responses without enforcing its required details.
    usage = ResponseUsage.model_construct(_fields_set=None, **payload)

    llm._record_usage(usage, "local-model")

    assert len(llm.usage_accumulator.turns) == 1
    turn = llm.usage_accumulator.turns[0]
    assert turn.prompt.total == 12
    assert turn.completion.total == 8
    assert turn.prompt.cache_read is None
    assert turn.prompt.cache_write is None
    assert turn.completion.reasoning is None


def test_requested_and_effective_service_tiers_are_recorded_in_turn_usage() -> None:
    llm = _build_responses_family_llm(
        Provider.RESPONSES,
        model_name="gpt-5.4",
        configured_service_tier="fast",
    )
    context = llm._responses_completion_context(RequestParams(model="gpt-5.4", service_tier="flex"))
    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 12,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 8,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 20,
        }
    )

    llm._record_usage(
        usage,
        context.model_name,
        requested_service_tier=context.requested_service_tier,
        service_tier="default",
    )

    turn = llm.usage_accumulator.turns[-1]
    assert turn.requested_service_tier == "flex"
    assert turn.service_tier == "default"


def test_codexresponses_request_service_tier_rejects_flex() -> None:
    llm = _build_responses_family_llm(Provider.CODEX_RESPONSES)

    with pytest.raises(ModelConfigError, match="does not support service tier 'flex'"):
        llm._build_response_args(
            input_items=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
            request_params=RequestParams(model="gpt-5.3-codex", service_tier="flex"),
            tools=None,
        )


def test_responses_chatgpt_request_service_tier_rejects_flex() -> None:
    llm = _build_responses_family_llm(
        Provider.RESPONSES,
        model_name="gpt-5.3-chat-latest",
    )

    with pytest.raises(ModelConfigError, match="gpt-5.3-chat-latest"):
        llm._build_response_args(
            input_items=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
            request_params=RequestParams(model="gpt-5.3-chat-latest", service_tier="flex"),
            tools=None,
        )


def test_web_search_override_disables_configured_web_search_tool() -> None:
    llm = _build_responses_llm_with_web_search(
        OpenAIWebSearchSettings(enabled=True),
        override=False,
    )

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "latest news"}],
            }
        ],
        request_params=RequestParams(model="gpt-5-mini"),
        tools=None,
    )

    assert "tools" not in args
    assert llm.web_search_enabled is False

    include_payload = args.get("include")
    assert isinstance(include_payload, list)
    assert RESPONSE_INCLUDE_WEB_SEARCH_SOURCES not in include_payload


def test_responses_web_search_enabled_property_tracks_config() -> None:
    llm = _build_responses_llm_with_web_search(OpenAIWebSearchSettings(enabled=True))
    assert llm.web_search_enabled is True


def test_openresponses_web_search_does_not_inherit_openai_settings() -> None:
    settings = Settings(
        openai=OpenAISettings(
            api_key="test-key",
            web_search=OpenAIWebSearchSettings(enabled=True),
        )
    )
    llm = OpenResponsesLLM(
        context=Context(config=settings),
        model="unsloth/Qwen3.5-9B-GGUF",
        name="openresponses-web-search-test",
    )

    assert llm.web_search_enabled is False

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "latest news"}],
            }
        ],
        request_params=RequestParams(model="unsloth/Qwen3.5-9B-GGUF"),
        tools=None,
    )

    assert "tools" not in args


def test_openresponses_web_search_uses_own_provider_settings() -> None:
    settings = Settings(
        openresponses=OpenResponsesSettings(
            api_key="test-key",
            web_search=OpenAIWebSearchSettings(enabled=True),
        )
    )
    llm = OpenResponsesLLM(
        context=Context(config=settings),
        model="unsloth/Qwen3.5-9B-GGUF",
        name="openresponses-web-search-test",
    )

    assert llm.web_search_enabled is True

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "latest news"}],
            }
        ],
        request_params=RequestParams(model="unsloth/Qwen3.5-9B-GGUF"),
        tools=None,
    )

    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert len(tools_payload) == 1
    assert tools_payload[0]["type"] == "web_search"


def test_openresponses_rejects_provider_managed_mcp_tools() -> None:
    llm = _build_responses_family_llm(
        Provider.OPENRESPONSES,
        model_name="openai/gpt-oss-120b",
    )
    llm.set_provider_managed_mcp_state(
        ProviderManagedMCPState(
            attachments=(
                ProviderManagedMCPAttachment(
                    server_name="stripe",
                    server_description="Stripe official MCP",
                    server_url="https://mcp.stripe.com",
                ),
            )
        )
    )

    with pytest.raises(ModelConfigError, match="Provider-managed MCP is not supported"):
        llm._build_response_args(
            input_items=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                }
            ],
            request_params=RequestParams(model="openai/gpt-oss-120b"),
            tools=None,
        )


def test_codexresponses_rejects_provider_managed_mcp_tools() -> None:
    llm = _build_responses_family_llm(
        Provider.CODEX_RESPONSES,
        model_name="gpt-5.4",
    )
    llm.set_provider_managed_mcp_state(
        ProviderManagedMCPState(
            attachments=(
                ProviderManagedMCPAttachment(
                    server_name="stripe",
                    server_description="Stripe official MCP",
                    server_url="https://mcp.stripe.com/mcp",
                ),
            )
        )
    )

    with pytest.raises(ModelConfigError, match="Provider-managed MCP is not supported"):
        llm._build_response_args(
            input_items=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                }
            ],
            request_params=RequestParams(model="gpt-5.4"),
            tools=None,
        )


def test_codex_web_search_defaults_disabled() -> None:
    llm = _build_codex_responses_llm_with_web_search()

    assert llm.web_search_enabled is False

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "latest news"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.3-codex"),
        tools=None,
    )

    assert args["tool_choice"] == "auto"
    assert "tools" not in args


def test_codex_web_search_enabled_adds_tool_payload() -> None:
    llm = _build_codex_responses_llm_with_web_search(
        OpenAIWebSearchSettings(
            enabled=True,
            allowed_domains=["openai.com"],
            external_web_access=True,
            search_context_size="high",
        )
    )

    assert llm.web_search_enabled is True

    args = llm._build_response_args(
        input_items=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "latest news"}],
            }
        ],
        request_params=RequestParams(model="gpt-5.3-codex"),
        tools=None,
    )

    assert args["tool_choice"] == "auto"
    tools_payload = args.get("tools")
    assert isinstance(tools_payload, list)
    assert len(tools_payload) == 1
    web_tool = tools_payload[0]
    assert web_tool["type"] == "web_search"
    assert web_tool["filters"]["allowed_domains"] == ["openai.com"]
    assert web_tool["external_web_access"] is True

    include_payload = args.get("include")
    assert isinstance(include_payload, list)
    assert RESPONSE_INCLUDE_WEB_SEARCH_SOURCES in include_payload


def test_extract_web_search_metadata_captures_tool_and_citations() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="web_search_call",
                id="ws_123",
                status="completed",
                action=SimpleNamespace(
                    type="search",
                    queries=["openai news"],
                    sources=[SimpleNamespace(type="url", url="https://openai.com/blog")],
                ),
            ),
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        type="output_text",
                        text="OpenAI announced updates.",
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                start_index=0,
                                end_index=24,
                                title="OpenAI Blog",
                                url="https://openai.com/blog",
                            )
                        ],
                    )
                ],
            ),
        ]
    )

    web_tools, citations = harness._extract_web_search_metadata(response)

    assert len(web_tools) == 1
    tool_block = web_tools[0]
    assert isinstance(tool_block, TextContent)
    tool_payload = json.loads(tool_block.text)
    assert tool_payload["type"] == "server_tool_use"
    assert tool_payload["name"] == "web_search"
    assert tool_payload["action"] == "search"

    citation_urls = {
        json.loads(citation.text).get("url")
        for citation in citations
        if isinstance(citation, TextContent)
    }
    assert "https://openai.com/blog" in citation_urls


def test_web_citation_dedupe_key_casefolds_metadata() -> None:
    assert ResponsesOutputMixin._web_citation_dedupe_key(
        {"title": " Straße ", "source": " WEB "}
    ) == ResponsesOutputMixin._web_citation_dedupe_key({"title": "strasse", "source": "web"})


def test_extract_provider_mcp_metadata_captures_remote_activity() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="mcp_list_tools",
                id="mcp_list_123",
                server_label="stripe",
                status="completed",
            ),
            SimpleNamespace(
                type="mcp_call",
                id="mcp_call_123",
                call_id="call_123",
                server_label="stripe",
                name="create_payment_link",
                status="completed",
                arguments='{"amount": 42, "currency": "usd"}',
                output='{"url":"https://pay.stripe.com/test"}',
            ),
        ]
    )

    payloads = harness._extract_provider_mcp_metadata(response)

    assert len(payloads) == 3
    assert isinstance(payloads[0], TextContent)
    list_payload = json.loads(payloads[0].text)
    assert list_payload["type"] == "mcp_tool_use"
    assert list_payload["provider_tool_type"] == "mcp_list_tools"
    assert list_payload["server_name"] == "stripe"

    assert isinstance(payloads[1], TextContent)
    call_payload = json.loads(payloads[1].text)
    assert call_payload["type"] == "mcp_tool_use"
    assert call_payload["provider_tool_type"] == "mcp_call"
    assert call_payload["id"] == "call_123"
    assert call_payload["name"] == "create_payment_link"
    assert call_payload["server_name"] == "stripe"
    assert call_payload["input"] == {"amount": 42, "currency": "usd"}

    assert isinstance(payloads[2], TextContent)
    result_payload = json.loads(payloads[2].text)
    assert result_payload["type"] == "mcp_tool_result"
    assert result_payload["tool_use_id"] == "call_123"
    assert result_payload["tool_use_id"] == call_payload["id"]
    assert result_payload["is_error"] is False
    assert result_payload["content"] == [
        {"type": "text", "text": '{"url":"https://pay.stripe.com/test"}'}
    ]


def test_extract_provider_mcp_metadata_uses_clean_tool_use_ids() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="mcp_call",
                id="  mcp_call_123  ",
                call_id=123,
                server_label="  stripe  ",
                name="   ",
                tool_name="  create_payment_link  ",
                status="  completed  ",
                output="done",
            ),
        ]
    )

    payloads = harness._extract_provider_mcp_metadata(response)

    assert len(payloads) == 2
    assert isinstance(payloads[0], TextContent)
    call_payload = json.loads(payloads[0].text)
    assert call_payload["id"] == "mcp_call_123"
    assert call_payload["name"] == "create_payment_link"
    assert call_payload["server_name"] == "stripe"
    assert call_payload["status"] == "completed"
    assert isinstance(payloads[1], TextContent)
    result_payload = json.loads(payloads[1].text)
    assert result_payload["tool_use_id"] == "mcp_call_123"


def test_extract_provider_mcp_metadata_rejects_approval_requests() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[SimpleNamespace(type="mcp_approval_request", id="approval_123")]
    )

    with pytest.raises(RuntimeError, match="approval requests are not supported"):
        harness._extract_provider_mcp_metadata(response)


def test_extract_raw_mcp_list_tools_items_preserves_raw_payload() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="mcp_list_tools",
                id="mcpl_123",
                server_label="huggingface",
                tools=[{"name": "hf_whoami", "description": "Who am I?"}],
            )
        ]
    )

    payloads = harness._extract_raw_mcp_list_tools_items(response)

    assert len(payloads) == 1
    assert isinstance(payloads[0], TextContent)
    payload = json.loads(payloads[0].text)
    assert payload == {
        "type": "mcp_list_tools",
        "id": "mcpl_123",
        "server_label": "huggingface",
        "tools": [{"name": "hf_whoami", "description": "Who am I?"}],
    }


def test_extract_raw_mcp_list_tools_items_cleans_string_metadata() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="mcp_list_tools",
                id="  mcpl_123  ",
                server_label="  huggingface  ",
                tools=[],
            )
        ]
    )

    payloads = harness._extract_raw_mcp_list_tools_items(response)

    assert len(payloads) == 1
    assert isinstance(payloads[0], TextContent)
    payload = json.loads(payloads[0].text)
    assert payload["id"] == "mcpl_123"
    assert payload["server_label"] == "huggingface"


def test_extract_tool_search_metadata_captures_server_side_deferred_loading() -> None:
    harness = _OutputHarness()
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="tool_search_call",
                id="  tsc_123  ",
                call_id="  call_123  ",
                execution="  server  ",
                status="  completed  ",
                arguments={"q": "stripe"},
            ),
            SimpleNamespace(
                type="tool_search_output",
                id="  tso_123  ",
                call_id="  call_123  ",
                execution="  server  ",
                status="  completed  ",
                tools=[
                    {"type": "mcp", "server_label": "stripe", "name": "create_payment_link"},
                    {"type": "mcp", "server_label": "stripe", "name": "list_products"},
                ],
            ),
        ]
    )

    payloads = harness._extract_tool_search_metadata(response)

    assert len(payloads) == 2
    assert isinstance(payloads[0], TextContent)
    call_payload = json.loads(payloads[0].text)
    assert call_payload["type"] == "server_tool_use"
    assert call_payload["name"] == "tool_search"
    assert call_payload["provider_tool_type"] == "tool_search_call"
    assert call_payload["id"] == "tsc_123"
    assert call_payload["call_id"] == "call_123"
    assert call_payload["execution"] == "server"
    assert call_payload["status"] == "completed"
    assert call_payload["input"] == {"q": "stripe"}

    assert isinstance(payloads[1], TextContent)
    output_payload = json.loads(payloads[1].text)
    assert output_payload["type"] == "server_tool_use"
    assert output_payload["name"] == "tool_search"
    assert output_payload["provider_tool_type"] == "tool_search_output"
    assert output_payload["id"] == "tso_123"
    assert output_payload["call_id"] == "call_123"
    assert output_payload["execution"] == "server"
    assert output_payload["status"] == "completed"
    assert output_payload["tools"] == [
        {"type": "mcp", "server_label": "stripe", "name": "create_payment_link"},
        {"type": "mcp", "server_label": "stripe", "name": "list_products"},
    ]
    assert output_payload["tool_count"] == 2


def test_convert_message_to_items_replays_tool_search_history_from_server_tool_channel() -> None:
    harness = _ContentHarness()
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="Deferred tools loaded.")],
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "server_tool_use",
                            "name": "tool_search",
                            "provider_tool_type": "tool_search_call",
                            "id": "tsc_123",
                            "call_id": "call_123",
                            "status": "completed",
                            "execution": "server",
                            "input": {"q": "stripe"},
                        }
                    ),
                ),
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "server_tool_use",
                            "name": "tool_search",
                            "provider_tool_type": "tool_search_output",
                            "id": "tso_123",
                            "call_id": "call_123",
                            "status": "completed",
                            "execution": "server",
                            "tools": [
                                {
                                    "type": "mcp",
                                    "server_label": "stripe",
                                    "name": "create_payment_link",
                                }
                            ],
                        }
                    ),
                ),
            ]
        },
    )

    items = harness._convert_message_to_items(message)

    assert [item["type"] for item in items] == [
        "tool_search_call",
        "tool_search_output",
        "message",
    ]
    assert items[0]["arguments"] == {"q": "stripe"}
    assert items[1]["tools"] == [
        {"type": "mcp", "server_label": "stripe", "name": "create_payment_link"}
    ]
    assert items[2]["content"] == [{"type": "output_text", "text": "Deferred tools loaded."}]


def test_tool_search_history_replay_cleans_string_metadata() -> None:
    harness = _ContentHarness()
    message = PromptMessageExtended(
        role="assistant",
        content=[],
        channels={
            ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "type": "server_tool_use",
                            "provider_tool_type": "tool_search_call",
                            "id": "  tsc_123  ",
                            "call_id": "   ",
                            "status": 123,
                            "execution": "  server  ",
                            "input": {"q": "stripe"},
                        }
                    ),
                ),
            ]
        },
    )

    items = harness._convert_message_to_items(message)

    assert items == [
        {
            "type": "tool_search_call",
            "id": "tsc_123",
            "execution": "server",
            "arguments": {"q": "stripe"},
        }
    ]


def test_tool_fallback_notifications_support_web_search_call() -> None:
    harness = _StreamingHarness()
    web_search_call = SimpleNamespace(
        type="web_search_call",
        id="ws_123",
    )

    harness._emit_tool_notification_fallback([web_search_call], set(), model="gpt-test")

    events = harness.events
    assert [event for event, _payload in events] == ["start", "stop"]
    assert events[0][1]["tool_use_id"] == "ws_123"
    assert events[0][1]["tool_name"] == "web_search"


def test_tool_fallback_notifications_support_tool_search_call() -> None:
    harness = _StreamingHarness()
    tool_search_call = SimpleNamespace(
        type="tool_search_call",
        id="tsc_123",
        call_id="call_123",
    )

    harness._emit_tool_notification_fallback([tool_search_call], set(), model="gpt-test")

    events = harness.events
    assert [event for event, _payload in events] == ["start", "stop"]
    assert events[0][1]["tool_use_id"] == "call_123"
    assert events[0][1]["tool_name"] == "tool_search"


def test_tool_fallback_notifications_preserve_mcp_list_tools_server_label() -> None:
    harness = _StreamingHarness()
    list_tools_call = SimpleNamespace(
        type="mcp_list_tools",
        id="mcp_123",
        server_label="stripe",
    )

    harness._emit_tool_notification_fallback([list_tools_call], set(), model="gpt-test")

    events = harness.events
    assert [event for event, _payload in events] == ["start", "stop"]
    assert events[0][1]["tool_use_id"] == "mcp_123"
    assert events[0][1]["tool_name"] == "stripe/mcp_list_tools"
    assert events[0][1]["presentation_family"] == "remote_tool_listing"


def test_openresponses_tool_fallback_dedupes_mcp_call_by_call_id() -> None:
    harness = _OpenResponsesStreamingHarness()
    mcp_call = SimpleNamespace(
        type="mcp_call",
        id="mcp_call_123",
        call_id="call_123",
        server_label="stripe",
        name="create_payment_link",
    )

    harness._emit_tool_notification_fallback(
        [mcp_call],
        set(),
        model="gpt-test",
        notified_tool_use_ids={"call_123"},
    )

    assert harness.events == []


def test_openresponses_terminal_event_accepts_response_done() -> None:
    final_response = SimpleNamespace(id="resp_done")
    state = _OpenResponsesStreamState()

    handled = OpenResponsesStreamingMixin._handle_openresponses_terminal_event(
        SimpleNamespace(type="response.done", response=final_response),
        "response.done",
        state,
    )

    assert handled is True
    assert state.final_response is final_response


@pytest.mark.asyncio
async def test_openresponses_mcp_call_status_waits_for_done_item() -> None:
    harness = _OpenResponsesStreamingHarness()
    final_response = SimpleNamespace(output=[], usage=None)
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item_id="mcp_call_123",
                item=SimpleNamespace(
                    type="mcp_call",
                    id="mcp_call_123",
                    server_label="stripe",
                    name="initial_name",
                ),
            ),
            SimpleNamespace(
                type="response.mcp_call.completed",
                output_index=0,
                item_id="mcp_call_123",
            ),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item_id="mcp_call_123",
                item=SimpleNamespace(
                    type="mcp_call",
                    id="mcp_call_123",
                    server_label="stripe",
                    name="final_name",
                ),
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    await harness._process_stream(stream, model="gpt-test", capture_filename=None)

    stop_payloads = [payload for event, payload in harness.events if event == "stop"]
    assert len(stop_payloads) == 1
    assert stop_payloads[0]["tool_name"] == "stripe/final_name"


def test_tool_search_arguments_chunk_normalizes_attr_object_view() -> None:
    assert _tool_search_arguments_chunk(_AttrObjectView({})) is None
    assert _tool_search_arguments_chunk(_AttrObjectView({"paths": ["mcp_huggingface"]})) == (
        '{"paths": ["mcp_huggingface"]}'
    )


@pytest.mark.asyncio
async def test_stream_process_emits_tool_search_events() -> None:
    harness = _StreamingHarness()
    final_response = SimpleNamespace(
        output=[SimpleNamespace(type="tool_search_call", id="tsc_123", call_id="call_123")],
        usage=None,
    )
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(
                    type="tool_search_call",
                    id="tsc_123",
                    call_id="call_123",
                    arguments={"q": "stripe"},
                ),
                item_id="tsc_123",
            ),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item=SimpleNamespace(
                    type="tool_search_call",
                    id="tsc_123",
                    call_id="call_123",
                    status="completed",
                ),
                item_id="tsc_123",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    await harness._process_stream(stream, model="gpt-test", capture_filename=None)

    event_types = [event for event, _payload in harness.events]
    assert event_types == ["start", "replace", "stop"]

    start_payload = harness.events[0][1]
    assert start_payload["tool_name"] == "tool_search"
    assert start_payload["tool_use_id"] == "call_123"
    assert start_payload["presentation_family"] == "remote_tool_search"
    assert start_payload["preserve_details"] is True
    assert start_payload["tool_display_name"] == "Deferred tool search"
    assert start_payload["chunk"] == '{"q": "stripe"}'

    replace_payload = harness.events[1][1]
    assert replace_payload["tool_name"] == "tool_search"
    assert replace_payload["presentation_family"] == "remote_tool_search"
    assert replace_payload["tool_display_name"] == "Deferred tool search"
    assert replace_payload["chunk"] == "deferred tool search complete"

    stop_payload = harness.events[2][1]
    assert stop_payload["tool_name"] == "tool_search"
    assert stop_payload["presentation_family"] == "remote_tool_search"
    assert stop_payload["tool_display_name"] == "Deferred tool search"


@pytest.mark.asyncio
async def test_stream_process_emits_tool_search_status_when_arguments_are_empty() -> None:
    harness = _StreamingHarness()
    final_response = SimpleNamespace(
        output=[SimpleNamespace(type="tool_search_call", id="tsc_123", call_id="call_123")],
        usage=None,
    )
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(
                    type="tool_search_call",
                    id="tsc_123",
                    call_id="call_123",
                    arguments={},
                ),
                item_id="tsc_123",
            ),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item=SimpleNamespace(
                    type="tool_search_call",
                    id="tsc_123",
                    call_id="call_123",
                    status="completed",
                    arguments={},
                ),
                item_id="tsc_123",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    await harness._process_stream(stream, model="gpt-test", capture_filename=None)

    start_payload = harness.events[0][1]
    assert start_payload["chunk"] == "searching deferred tools..."


@pytest.mark.asyncio
async def test_stream_process_emits_web_search_status_events() -> None:
    harness = _StreamingHarness()
    final_response = SimpleNamespace(
        output=[SimpleNamespace(type="web_search_call", id="ws_123")],
        usage=None,
    )
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(type="web_search_call", id="ws_123"),
                item_id="ws_123",
            ),
            SimpleNamespace(
                type="response.web_search_call.searching",
                output_index=0,
                item_id="ws_123",
            ),
            SimpleNamespace(
                type="response.web_search_call.completed",
                output_index=0,
                item_id="ws_123",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    await harness._process_stream(stream, model="gpt-test", capture_filename=None)

    event_types = [event for event, _payload in harness.events]
    assert event_types.count("start") >= 1
    assert "status" in event_types
    assert event_types.count("stop") >= 1

    first_start_payload = next(
        payload for event_type, payload in harness.events if event_type == "start"
    )
    assert first_start_payload["tool_name"] == "web_search"
    assert first_start_payload["presentation_family"] == "web_search"
    assert first_start_payload["tool_display_name"] == "Searching the web"
    assert first_start_payload["chunk"] == "starting search..."


@pytest.mark.asyncio
async def test_stream_process_emits_mcp_status_events_with_mcp_copy() -> None:
    harness = _StreamingHarness()
    final_response = SimpleNamespace(
        output=[SimpleNamespace(type="mcp_list_tools", id="mcp_123")],
        usage=None,
    )
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(type="mcp_list_tools", id="mcp_123"),
                item_id="mcp_123",
            ),
            SimpleNamespace(
                type="response.mcp_list_tools.in_progress",
                output_index=0,
                item_id="mcp_123",
            ),
            SimpleNamespace(
                type="response.mcp_list_tools.completed",
                output_index=0,
                item_id="mcp_123",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    await harness._process_stream(stream, model="gpt-test", capture_filename=None)

    status_payloads = [payload for event_type, payload in harness.events if event_type == "status"]
    assert status_payloads
    assert status_payloads[0]["presentation_family"] == "remote_tool_listing"
    assert status_payloads[0]["tool_display_name"] == "Loading remote tools"
    assert status_payloads[0]["chunk"] == "loading remote tools..."
    assert status_payloads[-1]["chunk"] == "remote tools loaded"


@pytest.mark.asyncio
async def test_stream_process_emits_named_mcp_call_result_events() -> None:
    harness = _StreamingHarness()
    final_item = SimpleNamespace(
        type="mcp_call",
        id="mcp_call_123",
        server_label="stripe",
        name="create_payment_link",
        status="completed",
        output='{"url":"https://pay.stripe.com/test"}',
    )
    final_response = SimpleNamespace(output=[final_item], usage=None)
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(
                    type="mcp_call",
                    id="mcp_call_123",
                    server_label="stripe",
                    name="create_payment_link",
                ),
                item_id="mcp_call_123",
            ),
            SimpleNamespace(
                type="response.mcp_call_arguments.delta",
                output_index=0,
                item_id="mcp_call_123",
                delta='{"amount":42}',
            ),
            SimpleNamespace(
                type="response.mcp_call.completed",
                output_index=0,
                item_id="mcp_call_123",
            ),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item=final_item,
                item_id="mcp_call_123",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    await harness._process_stream(stream, model="gpt-test", capture_filename=None)

    start_payload = next(payload for event, payload in harness.events if event == "start")
    assert start_payload["tool_name"] == "stripe/create_payment_link"
    assert start_payload["presentation_family"] == "remote_tool"
    assert start_payload["preserve_details"] is True
    assert start_payload["tool_display_name"] == "remote tool: create_payment_link"

    replace_payloads = [payload for event, payload in harness.events if event == "replace"]
    assert replace_payloads[0]["chunk"] == '{"amount":42}'
    assert replace_payloads[-1]["tool_display_name"] == "remote tool: create_payment_link"
    assert "https://pay.stripe.com/test" in replace_payloads[-1]["chunk"]

    stop_indices = [
        index for index, (event, _payload) in enumerate(harness.events) if event == "stop"
    ]
    assert len(stop_indices) == 1
    last_replace_index = max(
        index for index, (event, _payload) in enumerate(harness.events) if event == "replace"
    )
    assert stop_indices[0] > last_replace_index

    stop_payload = harness.events[stop_indices[0]][1]
    assert stop_payload["tool_name"] == "stripe/create_payment_link"
    assert stop_payload["tool_display_name"] == "remote tool: create_payment_link"


@pytest.mark.asyncio
async def test_stream_process_preserves_initial_mcp_call_arguments_before_deltas() -> None:
    harness = _StreamingHarness()
    final_item = SimpleNamespace(
        type="mcp_call",
        id="mcp_call_123",
        server_label="stripe",
        name="create_payment_link",
        status="completed",
        output='{"url":"https://pay.stripe.com/test"}',
    )
    final_response = SimpleNamespace(output=[final_item], usage=None)
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(
                    type="mcp_call",
                    id="mcp_call_123",
                    server_label="stripe",
                    name="create_payment_link",
                    arguments='{"amount":',
                ),
                item_id="mcp_call_123",
            ),
            SimpleNamespace(
                type="response.mcp_call_arguments.delta",
                output_index=0,
                item_id="mcp_call_123",
                delta="42}",
            ),
            SimpleNamespace(
                type="response.mcp_call.completed",
                output_index=0,
                item_id="mcp_call_123",
            ),
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item=final_item,
                item_id="mcp_call_123",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    await harness._process_stream(stream, model="gpt-test", capture_filename=None)

    start_payload = next(payload for event, payload in harness.events if event == "start")
    assert start_payload["chunk"] == '{"amount":'

    delta_payloads = [payload for event, payload in harness.events if event == "delta"]
    assert delta_payloads[0]["chunk"] == "42}"

    replace_payloads = [payload for event, payload in harness.events if event == "replace"]
    assert replace_payloads[-1]["chunk"] == '{"url":"https://pay.stripe.com/test"}'


@pytest.mark.asyncio
async def test_stream_process_finalizes_mcp_call_when_done_event_is_missing() -> None:
    harness = _StreamingHarness()
    final_item = SimpleNamespace(
        type="mcp_call",
        id="mcp_call_123",
        server_label="stripe",
        name="create_payment_link",
        status="completed",
        output='{"url":"https://pay.stripe.com/test"}',
    )
    final_response = SimpleNamespace(output=[final_item], usage=None, status="completed")
    stream = _FakeResponsesStream(
        events=[
            SimpleNamespace(
                type="response.output_item.added",
                output_index=0,
                item=SimpleNamespace(
                    type="mcp_call",
                    id="mcp_call_123",
                    server_label="stripe",
                    name="create_payment_link",
                ),
                item_id="mcp_call_123",
            ),
            SimpleNamespace(
                type="response.mcp_call.completed",
                output_index=0,
                item_id="mcp_call_123",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )

    result, reasoning = await harness._process_stream(
        stream,
        model="gpt-test",
        capture_filename=None,
    )

    assert result is final_response
    assert reasoning == []
    replace_payloads = [payload for event, payload in harness.events if event == "replace"]
    assert replace_payloads[-1]["chunk"] == '{"url":"https://pay.stripe.com/test"}'
    stop_payloads = [payload for event, payload in harness.events if event == "stop"]
    assert len(stop_payloads) == 1
    assert stop_payloads[0]["tool_name"] == "stripe/create_payment_link"


class _LimitedStreamingHarness(_StreamingHarness):
    def __init__(self, limit: int | None) -> None:
        super().__init__()
        self._limit = limit

    def _get_model_params(self, model_name: str | None) -> Any:
        del model_name
        return SimpleNamespace(tool_input_stream_delta_limit=self._limit)


def _custom_tool_input_stream(delta_count: int) -> _FakeResponsesStream:
    final_response = SimpleNamespace(output=[], usage=None)
    added = SimpleNamespace(
        type="response.output_item.added",
        output_index=0,
        item=SimpleNamespace(type="custom_tool_call", id="ctc_1", call_id="call_1", name="shell"),
        item_id="ctc_1",
    )
    deltas = [
        SimpleNamespace(
            type="response.custom_tool_call_input.delta",
            output_index=0,
            item_id="ctc_1",
            delta="   ",
        )
        for _ in range(delta_count)
    ]
    return _FakeResponsesStream(
        events=[
            added,
            *deltas,
            SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item=SimpleNamespace(
                    type="custom_tool_call",
                    id="ctc_1",
                    call_id="call_1",
                    name="shell",
                    status="completed",
                ),
                item_id="ctc_1",
            ),
            SimpleNamespace(type="response.completed", response=final_response),
        ],
        final_response=final_response,
    )


@pytest.mark.asyncio
async def test_runaway_tool_input_stream_raises_after_model_limit() -> None:
    from fast_agent.llm.fastagent_llm import FastAgentLLM
    from fast_agent.llm.provider.streaming_timeouts import ToolInputRunawayError

    harness = _LimitedStreamingHarness(limit=5)

    with pytest.raises(ToolInputRunawayError) as caught:
        await harness._process_stream(
            _custom_tool_input_stream(6), model="gpt-test", capture_filename=None
        )

    assert caught.value.tool_name == "shell"
    assert caught.value.deltas == 6
    assert caught.value.whitespace_only_deltas == 6
    assert FastAgentLLM._is_fatal_retry_error(caught.value) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "deltas"), [(5, 5), (None, 200)])
async def test_tool_input_stream_within_limit_or_unlimited_completes(
    limit: int | None, deltas: int
) -> None:
    harness = _LimitedStreamingHarness(limit=limit)

    await harness._process_stream(
        _custom_tool_input_stream(deltas), model="gpt-test", capture_filename=None
    )
