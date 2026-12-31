from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    ContentBlock,
    EmbeddedResource,
)

from fast_agent.constants import (
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    FAST_AGENT_COMPACTION_CHANNEL,
    OPENAI_ASSISTANT_MESSAGE_ITEMS,
    OPENAI_COMPACTION_ITEMS,
    OPENAI_COMPACTION_TRIGGER,
    OPENAI_MCP_LIST_TOOLS_ITEMS,
    OPENAI_REASONING_ENCRYPTED,
    OPENAI_TOOL_CALL_METADATA,
)
from fast_agent.core.exceptions import ModelConfigError, ProviderCheckpointError
from fast_agent.llm.compaction_support import CompactionStrategy, read_compaction_metadata
from fast_agent.llm.model_mime_support import RESPONSES_AUDIO_MIME_TYPES
from fast_agent.llm.provider.converter_media import record_converter_media
from fast_agent.llm.provider.openai.compaction_replay import (
    compaction_replay_origin,
    parse_compaction_replay,
)
from fast_agent.llm.provider.openai.reasoning_replay import parse_reasoning_replay
from fast_agent.llm.provider.openai.tool_event_helpers import first_nonempty_string
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.helpers.content_helpers import (
    canonicalize_tool_result_content_for_llm,
    get_image_data,
    get_resource_uri,
    get_text,
    is_image_content,
    is_resource_content,
    is_resource_link,
    is_text_content,
)
from fast_agent.mcp.mime_utils import is_image_mime_type, is_text_mime_type, normalize_mime_type
from fast_agent.tools.apply_patch_tool import APPLY_PATCH_INPUT_FIELD
from fast_agent.types.assistant_message_phase import coerce_assistant_message_phase

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from openai.types.responses import ResponseInputAudioURLParam

    from fast_agent.core.logging.logger import Logger
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.types.assistant_message_phase import AssistantMessagePhase


class _ToolCallProvenance(TypedDict):
    type: Literal["function_call", "custom_tool_call"]
    call_id: str
    id: NotRequired[str]


def _inline_audio_part(content: ContentBlock, mime_type: str) -> ResponseInputAudioURLParam:
    if mime_type not in RESPONSES_AUDIO_MIME_TYPES:
        raise ModelConfigError(f"Unsupported Responses audio format: {mime_type}")
    if isinstance(content, AudioContent):
        data = content.data
    elif isinstance(content, EmbeddedResource) and isinstance(
        content.resource, BlobResourceContents
    ):
        data = content.resource.blob
    else:
        raise ModelConfigError("Responses audio requires embedded audio data, not a resource link.")
    prefix = f"data:{mime_type};base64,"
    if len(prefix) + len(data) > 50 * 1024 * 1024:
        raise ModelConfigError("Inline Responses audio exceeds the 50 MiB data URL limit.")
    return {"type": "input_audio", "audio_url": prefix + data}


def developer_message_item(text: str) -> dict[str, Any]:
    """A ``developer`` input message, the stable home for the system prompt."""
    return {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": text}],
    }


class ResponsesContentMixin:
    if TYPE_CHECKING:
        logger: Logger
        _tool_call_id_map: dict[str, str]
        _tool_name_map: dict[str, str]
        _tool_kind_map: dict[str, str]

        @property
        def provider(self) -> Provider: ...

    def _tool_kind_state(self) -> dict[str, str]:
        tool_kind_map = getattr(self, "_tool_kind_map", None)
        if isinstance(tool_kind_map, dict):
            return tool_kind_map

        tool_kind_map = {}
        self._tool_kind_map = tool_kind_map
        return tool_kind_map

    def _resolve_tool_call_kind(
        self,
        *,
        tool_use_id: str | None,
        fc_id: str | None,
        call_id: str | None,
    ) -> str:
        tool_kind_map = self._tool_kind_state()
        for key in (tool_use_id, fc_id, call_id):
            if not key:
                continue
            kind = tool_kind_map.get(key)
            if kind in {"custom", "function"}:
                return kind
        return "function"

    def _record_tool_call_kind(
        self,
        *,
        tool_use_id: str,
        fc_id: str,
        call_id: str,
        kind: str,
    ) -> None:
        tool_kind_map = self._tool_kind_state()
        tool_kind_map[tool_use_id] = kind
        tool_kind_map[fc_id] = kind
        tool_kind_map[call_id] = kind

    def _convert_extended_messages_to_provider(
        self, messages: list[PromptMessageExtended]
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        native_audio = self._supports_native_audio()
        for msg in messages:
            items.extend(self._convert_message_to_items(msg, native_audio=native_audio))
        return self._dedupe_input_items(items)

    def _dedupe_input_items(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_keys: set[tuple[str, ...]] = set()
        deduped: list[dict[str, Any]] = []
        for item in items:
            key = self._input_item_dedupe_key(item)
            if key is not None:
                if key in seen_keys:
                    self.logger.debug(
                        "Dropping duplicate Responses item id",
                        duplicate_id=str(item.get("id")),
                    )
                    continue
                seen_keys.add(key)
            deduped.append(item)
        return deduped

    def _input_item_dedupe_key(self, item: dict[str, Any]) -> tuple[str, ...] | None:
        item_id = item.get("id")
        return (str(item_id),) if item_id else None

    def _supports_native_audio(self, model: object = None) -> bool:
        return False

    def _convert_message_to_items(
        self, msg: PromptMessageExtended, *, native_audio: bool = False
    ) -> list[dict[str, Any]]:
        channels = msg.channels or {}
        # Other Responses-family providers cannot read OpenAI checkpoints: they get
        # the checkpoint's visible text through ordinary conversion instead.
        if OPENAI_COMPACTION_TRIGGER in channels and self._replays_native_compaction():
            return [{"type": "compaction_trigger"}]
        items: list[dict[str, Any]] = []
        has_compaction = OPENAI_COMPACTION_ITEMS in channels
        if FAST_AGENT_COMPACTION_CHANNEL in channels and not has_compaction:
            # A damaged native checkpoint may have lost its replay channel entirely.
            metadata = read_compaction_metadata(msg)
            has_compaction = (
                metadata is not None and metadata.strategy == CompactionStrategy.OPENAI_COMPACTION
            )
        if has_compaction and self._replays_native_compaction():
            items.extend(self._compaction_input_items(channels))
            if FAST_AGENT_COMPACTION_CHANNEL in channels:
                # Only harness checkpoints replace their visible stand-in wholesale.
                return items
            # Restore compacted context first, then replay the response's new content.
        items.extend(self._extract_encrypted_reasoning_items(msg.channels))
        items.extend(self._extract_mcp_list_tools_items(msg))
        items.extend(self._extract_tool_search_items(msg))

        raw_assistant_items = self._extract_assistant_message_items(msg)

        if msg.tool_results:
            # Support for user audio doesn't imply support for audio in tool outputs.
            tool_audio = native_audio and self.provider in {
                Provider.RESPONSES,
                Provider.CODEX_RESPONSES,
            }
            items.extend(self._convert_tool_results(msg.tool_results, native_audio=tool_audio))
        if raw_assistant_items:
            items.extend(raw_assistant_items)
        else:
            message_item = self._build_message_item(
                msg.role,
                msg.content,
                phase=msg.phase,
                native_audio=native_audio,
            )
            if message_item:
                items.append(message_item)

        if msg.tool_calls and not msg.tool_results:
            items.extend(
                self._convert_tool_calls(
                    msg.tool_calls, replay_metadata=channels.get(OPENAI_TOOL_CALL_METADATA, ())
                )
            )

        return items

    def _extract_tool_search_items(
        self,
        msg: PromptMessageExtended,
    ) -> list[dict[str, Any]]:
        if msg.role != "assistant" or not msg.channels:
            return []

        raw_blocks = msg.channels.get(ANTHROPIC_SERVER_TOOLS_CHANNEL)
        if not raw_blocks:
            return []

        items: list[dict[str, Any]] = []
        for payload in self._json_channel_payloads(
            raw_blocks,
            malformed_log_message="Skipping malformed OpenAI tool_search replay payload",
        ):
            item = self._tool_search_payload_to_input_item(payload)
            if item is not None:
                items.append(item)
        return items

    @staticmethod
    def _tool_search_payload_to_input_item(payload: dict[str, Any]) -> dict[str, Any] | None:
        if payload.get("type") != "server_tool_use":
            return None

        provider_tool_type = payload.get("provider_tool_type")
        if provider_tool_type not in {"tool_search_call", "tool_search_output"}:
            return None

        item: dict[str, Any] = {"type": provider_tool_type}
        for field in ("id", "call_id", "status", "execution"):
            value = first_nonempty_string(payload.get(field))
            if value is not None:
                item[field] = value

        if provider_tool_type == "tool_search_call":
            input_payload = payload.get("input")
            if isinstance(input_payload, dict):
                item["arguments"] = dict(input_payload)
                return item

            arguments = payload.get("arguments")
            if arguments is not None:
                item["arguments"] = arguments
            return item

        tools = payload.get("tools")
        if not isinstance(tools, list):
            return None
        item["tools"] = list(tools)
        return item

    def _extract_mcp_list_tools_items(self, msg: PromptMessageExtended) -> list[dict[str, Any]]:
        if not msg.channels:
            return []

        raw_blocks = msg.channels.get(OPENAI_MCP_LIST_TOOLS_ITEMS)
        if not raw_blocks:
            return []

        items: list[dict[str, Any]] = []
        for payload in self._json_channel_payloads(
            raw_blocks,
            malformed_log_message="Skipping malformed OpenAI mcp_list_tools item",
        ):
            if payload.get("type") != "mcp_list_tools":
                continue
            items.append(dict(payload))
        return items

    def _extract_assistant_message_items(self, msg: PromptMessageExtended) -> list[dict[str, Any]]:
        if msg.role != "assistant" or not msg.channels:
            return []

        raw_blocks = msg.channels.get(OPENAI_ASSISTANT_MESSAGE_ITEMS)
        if not raw_blocks:
            return []

        items: list[dict[str, Any]] = []
        for payload in self._json_channel_payloads(
            raw_blocks,
            malformed_log_message="Skipping malformed OpenAI assistant message item",
        ):
            if payload.get("type") != "message":
                continue
            payload = dict(payload)
            payload["role"] = "assistant"
            phase = payload.get("phase")
            if phase is None and msg.phase is not None:
                payload["phase"] = msg.phase
            normalized_phase = coerce_assistant_message_phase(payload.get("phase"))
            if normalized_phase is not None:
                payload["phase"] = normalized_phase
            else:
                payload.pop("phase", None)
            items.append(payload)
        return items

    def _extract_encrypted_reasoning_items(
        self, channels: Mapping[str, Iterable[ContentBlock]] | None
    ) -> list[dict[str, Any]]:
        if not channels:
            return []
        encrypted_blocks = channels.get(OPENAI_REASONING_ENCRYPTED)
        if not encrypted_blocks:
            return []

        items: list[dict[str, Any]] = []
        for data in self._json_channel_payloads(
            encrypted_blocks,
            malformed_log_message="Skipping malformed encrypted reasoning block",
        ):
            item = parse_reasoning_replay(data)
            if item is None:
                continue
            items.append(dict(item))
        return items

    def _replays_native_compaction(self) -> bool:
        """Whether this route accepts OpenAI compaction items (opaque checkpoints)."""
        return False

    def _accepts_checkpoint_origin(self, origin: str | None) -> bool:
        """Whether this route can read a checkpoint produced on ``origin``."""
        del origin
        return True

    def _compaction_input_items(
        self, channels: Mapping[str, Iterable[ContentBlock]]
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        error = (
            "The provider checkpoint is unreadable. "
            "Restore the full history with `/history load <archive>`."
        )
        for block in channels.get(OPENAI_COMPACTION_ITEMS, ()):
            try:
                payload = json.loads(get_text(block) or "")
            except json.JSONDecodeError as exc:
                raise ProviderCheckpointError(error) from exc
            item = parse_compaction_replay(payload) if isinstance(payload, dict) else None
            if item is None:
                raise ProviderCheckpointError(error)
            origin = compaction_replay_origin(payload)
            if not self._accepts_checkpoint_origin(origin):
                # Envelopes without an origin predate xAI support: OpenAI produced them.
                route = f"'{origin}'" if origin else "OpenAI"
                raise ProviderCheckpointError(
                    f"This conversation was compacted on {route}, and that checkpoint can "
                    f"only be read there. Switch back to a model on {route}, or restore the "
                    "full history with `/history load <archive>`."
                )
            items.append(dict(item))
        if not items:
            raise ProviderCheckpointError(error)
        return items

    def _json_channel_payloads(
        self,
        blocks: Iterable[ContentBlock],
        *,
        malformed_log_message: str,
    ) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        for block in blocks:
            text = get_text(block)
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                self.logger.debug(malformed_log_message)
                continue
            if isinstance(payload, dict):
                payloads.append(payload)
        return payloads

    @staticmethod
    def _content_mime_type(content: ContentBlock) -> str | None:
        mime_type = getattr(content, "mime_type", None)
        if isinstance(content, EmbeddedResource):
            mime_type = getattr(content.resource, "mime_type", None)
        return mime_type

    @staticmethod
    def _content_filename(content: ContentBlock) -> str | None:
        uri = getattr(content, "uri", None)
        if isinstance(content, EmbeddedResource):
            uri = getattr(content.resource, "uri", None)
        if not uri:
            return None
        uri_str = str(uri)
        filename = uri_str.rsplit("/", 1)[-1] if "/" in uri_str else uri_str
        return filename or None

    def _content_to_audio_part(self, item: ContentBlock) -> ResponseInputAudioURLParam | None:
        mime = normalize_mime_type(self._content_mime_type(item))
        if mime and mime.startswith("audio/"):
            return _inline_audio_part(item, mime)
        return None

    def _content_to_input_text_part(self, content: ContentBlock) -> dict[str, Any] | None:
        if not is_resource_content(content):
            return None

        mime_type = self._content_mime_type(content) or "text/plain"
        if not is_text_mime_type(mime_type):
            return None

        text = get_text(content)
        if text is None:
            return None

        filename = self._content_filename(content) or "resource"
        return {
            "type": "input_text",
            "text": (
                f'<fastagent:file title="{filename}" mimetype="{mime_type}">\n'
                f"{text}\n"
                f"</fastagent:file>"
            ),
        }

    def _data_content_to_input_part(
        self, content: ContentBlock, *, mime_type: str | None
    ) -> dict[str, Any] | None:
        data = get_image_data(content)
        if not data or not mime_type:
            return None

        if is_image_mime_type(mime_type):
            return {"type": "input_image", "image_url": f"data:{mime_type};base64,{data}"}

        input_part: dict[str, Any] = {"type": "input_file", "file_data": data}
        filename = self._content_filename(content)
        if filename:
            input_part["filename"] = filename
        return input_part

    @staticmethod
    def _uri_to_input_part(resource_uri: str, *, mime_type: str | None) -> dict[str, Any]:
        if mime_type and is_image_mime_type(mime_type):
            return {"type": "input_image", "image_url": resource_uri}
        return {"type": "input_file", "file_url": resource_uri}

    def _resource_content_to_input_part(
        self, content: ContentBlock, *, mime_type: str | None
    ) -> dict[str, Any] | None:
        resource_uri = get_resource_uri(content)
        if not resource_uri:
            return None
        return self._uri_to_input_part(resource_uri, mime_type=mime_type)

    def _resource_link_to_input_part(
        self, content: ContentBlock, *, mime_type: str | None
    ) -> dict[str, Any] | None:
        resource_uri = getattr(content, "uri", None)
        if not resource_uri:
            return None
        return self._uri_to_input_part(str(resource_uri), mime_type=mime_type)

    def _content_to_input_part(self, content: ContentBlock) -> dict[str, Any] | None:
        mime_type = self._content_mime_type(content)
        if input_part := self._data_content_to_input_part(content, mime_type=mime_type):
            return input_part
        if is_resource_content(content):
            return self._resource_content_to_input_part(content, mime_type=mime_type)
        if is_resource_link(content):
            return self._resource_link_to_input_part(content, mime_type=mime_type)
        return None

    def _normalize_tool_ids(self, tool_use_id: str | None) -> tuple[str, str]:
        tool_use_id = tool_use_id or ""
        if tool_use_id.startswith("fc"):
            call_id = self._tool_call_id_map.get(tool_use_id)
            if call_id:
                return tool_use_id, call_id
            suffix = tool_use_id[3:] if tool_use_id.startswith("fc_") else tool_use_id[2:]
            call_id = f"call_{suffix}" if suffix else f"call_{tool_use_id}"
            return tool_use_id, call_id
        if tool_use_id.startswith("call_"):
            suffix = tool_use_id[len("call_") :]
            fc_id = f"fc_{suffix}" if suffix else f"fc_{tool_use_id}"
            return fc_id, tool_use_id
        return f"fc_{tool_use_id}", f"call_{tool_use_id}"

    @staticmethod
    def _normalize_text_format(response_format: Any) -> Any:
        if not isinstance(response_format, dict):
            return response_format
        if response_format.get("type") != "json_schema":
            return response_format

        normalized: dict[str, Any] = {"type": "json_schema"}
        json_schema = response_format.get("json_schema")
        if isinstance(json_schema, dict):
            if "name" in json_schema:
                normalized["name"] = json_schema["name"]
            if "schema" in json_schema:
                normalized["schema"] = json_schema["schema"]
            if "strict" in json_schema:
                normalized["strict"] = json_schema["strict"]

        for key in ("name", "schema", "strict"):
            if key in response_format:
                normalized[key] = response_format[key]

        return normalized

    def _build_message_item(
        self,
        role: str,
        content: list[ContentBlock],
        *,
        phase: AssistantMessagePhase | None = None,
        native_audio: bool = False,
    ) -> dict[str, Any] | None:
        if not content:
            return None
        parts = self._convert_content_parts(content, role, native_audio=native_audio)
        if not parts:
            return None
        item: dict[str, Any] = {
            "type": "message",
            "role": role,
            "content": parts,
        }
        if role == "assistant" and phase is not None:
            item["phase"] = phase
        return item

    def _convert_content_parts(
        self, content: list[ContentBlock], role: str, *, native_audio: bool = False
    ) -> list[Mapping[str, Any]]:
        parts: list[Mapping[str, Any]] = []
        text_type = "output_text" if role == "assistant" else "input_text"

        for slot, item in enumerate(content):
            if is_text_content(item):
                text = get_text(item) or ""
                parts.append({"type": text_type, "text": text})
                continue

            if native_audio and role == "user" and (audio := self._content_to_audio_part(item)):
                parts.append(audio)
                continue

            if is_resource_content(item):
                text_part = self._content_to_input_text_part(item)
                if text_part:
                    parts.append(text_part)
                    continue

            if is_image_content(item) or is_resource_content(item) or is_resource_link(item):
                input_part = self._content_to_input_part(item)
                if input_part:
                    parts.append(input_part)
                    continue

            if is_resource_link(item):
                name = getattr(item, "name", None) or "resource"
                uri = getattr(item, "uri", None)
                if uri:
                    parts.append({"type": text_type, "text": f"[{name}]({uri})"})
                    continue

            resource_uri = get_resource_uri(item)
            if resource_uri:
                parts.append({"type": text_type, "text": f"[Resource]({resource_uri})"})
                continue

            record_converter_media(
                item,
                converter="openai.responses",
                action="placeholder",
                reason="unsupported_audio" if isinstance(item, AudioContent) else "media_to_text",
                slot=slot,
                placeholder_slot=len(parts),
            )
            parts.append(
                {"type": text_type, "text": f"[Unsupported content: {type(item).__name__}]"}
            )

        return parts

    def _tool_call_provenance(
        self, blocks: Iterable[ContentBlock]
    ) -> dict[str, _ToolCallProvenance]:
        provenance: dict[str, _ToolCallProvenance] = {}
        for payload in self._json_channel_payloads(
            blocks, malformed_log_message="Skipping malformed OpenAI tool call metadata"
        ):
            tool_use_id = first_nonempty_string(payload.get("tool_use_id"))
            call_id = first_nonempty_string(payload.get("call_id"))
            item_type = payload.get("type")
            if not tool_use_id or not call_id:
                continue
            if item_type not in ("function_call", "custom_tool_call"):
                continue
            item: _ToolCallProvenance = {"type": item_type, "call_id": call_id}
            item_id = first_nonempty_string(payload.get("id"))
            if item_id is not None:
                item["id"] = item_id
            provenance[tool_use_id] = item
        return provenance

    def _convert_tool_calls(
        self,
        tool_calls: dict[str, CallToolRequest],
        *,
        replay_metadata: Iterable[ContentBlock] = (),
    ) -> list[dict[str, Any]]:
        provenance = self._tool_call_provenance(replay_metadata)
        items: list[dict[str, Any]] = []
        for index, (tool_use_id, request) in enumerate(tool_calls.items()):
            resolved_tool_use_id = tool_use_id or f"tool_{index}"
            name = request.params.name
            arguments = request.params.arguments or {}
            fc_id, call_id = self._normalize_tool_ids(resolved_tool_use_id)
            metadata = provenance.get(resolved_tool_use_id)
            if metadata is not None:
                fc_id = metadata.get("id", fc_id)
                call_id = metadata["call_id"]
            self._tool_call_id_map[resolved_tool_use_id] = call_id
            self._tool_name_map[resolved_tool_use_id] = name
            tool_kind = self._resolve_tool_call_kind(
                tool_use_id=resolved_tool_use_id,
                fc_id=fc_id,
                call_id=call_id,
            )
            if metadata is not None:
                tool_kind = "custom" if metadata["type"] == "custom_tool_call" else "function"
            self._record_tool_call_kind(
                tool_use_id=resolved_tool_use_id,
                fc_id=fc_id,
                call_id=call_id,
                kind=tool_kind,
            )
            if tool_kind == "custom":
                # Custom inputs are opaque text, not necessarily apply_patch syntax.
                # Preserve whitespace and indentation exactly as received.
                custom_input = arguments.get(APPLY_PATCH_INPUT_FIELD)
                item: dict[str, Any] = {
                    "type": "custom_tool_call",
                    "call_id": call_id,
                    "name": name,
                    "input": custom_input if isinstance(custom_input, str) else "",
                }
                if metadata is not None and "id" in metadata:
                    item["id"] = metadata["id"]
                items.append(item)
                continue

            items.append(
                {
                    "type": "function_call",
                    "id": fc_id,
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(arguments),
                }
            )
        return items

    def _convert_tool_results(
        self, tool_results: dict[str, Any], *, native_audio: bool = False
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for index, (tool_use_id, result) in enumerate(tool_results.items()):
            resolved_tool_use_id = tool_use_id or f"tool_{index}"
            fc_id, normalized_call_id = self._normalize_tool_ids(resolved_tool_use_id)
            call_id = self._tool_call_id_map.get(resolved_tool_use_id)
            if not call_id:
                call_id = normalized_call_id
            canonical_content = canonicalize_tool_result_content_for_llm(
                result,
                logger=self.logger,
                source="openai.responses",
            )
            output = self._tool_result_content_to_output(
                canonical_content, native_audio=native_audio
            )
            tool_kind = self._resolve_tool_call_kind(
                tool_use_id=resolved_tool_use_id,
                fc_id=fc_id,
                call_id=call_id,
            )
            self._record_tool_call_kind(
                tool_use_id=resolved_tool_use_id,
                fc_id=fc_id,
                call_id=call_id,
                kind=tool_kind,
            )
            output_type = (
                "custom_tool_call_output" if tool_kind == "custom" else "function_call_output"
            )
            items.append(
                {
                    "type": output_type,
                    "call_id": call_id,
                    "output": output,
                }
            )
        return items

    def _tool_result_content_to_output(
        self, contents: list[ContentBlock], *, native_audio: bool
    ) -> str | list[Mapping[str, Any]]:
        parts: list[Mapping[str, Any]] = []
        has_attachment = False
        for slot, item in enumerate(contents):
            if native_audio and (audio := self._content_to_audio_part(item)):
                parts.append(audio)
                has_attachment = True
                continue
            part, is_attachment = self._tool_result_item_to_part(item)
            if not is_attachment:
                record_converter_media(
                    item,
                    converter="openai.responses",
                    action="placeholder",
                    reason="unsupported_audio"
                    if isinstance(item, AudioContent)
                    else "media_to_text",
                    slot=slot,
                )
            parts.append(part)
            has_attachment = has_attachment or is_attachment

        if has_attachment:
            return parts
        return "\n".join(
            text
            for part in parts
            if part.get("type") == "input_text" and (text := part.get("text"))
        )

    def _tool_result_item_to_part(self, item: ContentBlock) -> tuple[dict[str, Any], bool]:
        text_part = self._tool_result_item_to_text_part(item)
        if text_part is not None:
            return text_part, False

        attachment_part = self._tool_result_item_to_attachment_part(item)
        if attachment_part is not None:
            return attachment_part, True

        fallback_part = self._tool_result_item_to_fallback_text_part(item)
        return fallback_part, False

    def _tool_result_item_to_text_part(self, item: ContentBlock) -> dict[str, Any] | None:
        if is_text_content(item):
            return {"type": "input_text", "text": get_text(item) or ""}
        if not is_resource_content(item):
            return None
        return self._content_to_input_text_part(item)

    def _tool_result_item_to_attachment_part(self, item: ContentBlock) -> dict[str, Any] | None:
        if not (is_image_content(item) or is_resource_content(item) or is_resource_link(item)):
            return None
        return self._content_to_input_part(item)

    def _tool_result_item_to_fallback_text_part(self, item: ContentBlock) -> dict[str, Any]:
        text = get_text(item)
        if text is not None:
            return {"type": "input_text", "text": text}

        resource_uri = get_resource_uri(item)
        if not resource_uri and is_resource_link(item):
            resource_uri = getattr(item, "uri", None)
        if resource_uri:
            return {"type": "input_text", "text": f"[Resource]({resource_uri})"}

        return {"type": "input_text", "text": f"[Unsupported content: {type(item).__name__}]"}
