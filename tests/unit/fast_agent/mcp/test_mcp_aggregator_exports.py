"""Export, MRO, and runtime-annotation parity tests for MCPAggregator decomposition."""

from typing import Any, get_type_hints

import pytest
from mcp import ReadResourceResult
from mcp_types import TextResourceContents

from fast_agent.context import Context
from fast_agent.context_dependent import ContextDependent
from fast_agent.mcp import (
    aggregator_prompts,
    aggregator_resources,
    aggregator_status,
    mcp_aggregator,
)
from fast_agent.mcp.mcp_aggregator import (
    SEP,
    MCPAggregator,
    MCPAttachOptions,
    MCPAttachResult,
    MCPDetachResult,
    MCPToolCatalog,
    NamespacedTool,
    ServerStats,
    ServerStatus,
    ToolNameResolution,
    _PromptNameResolution,
    canonical_resource_uri,
)


def test_mcp_aggregator_reexports_match_extracted_modules() -> None:
    assert ServerStats is aggregator_status.ServerStats
    assert ServerStatus is aggregator_status.ServerStatus
    assert _PromptNameResolution is aggregator_prompts._PromptNameResolution
    assert canonical_resource_uri is aggregator_resources.canonical_resource_uri
    assert SEP == "__"
    assert MCPToolCatalog is not None
    assert NamespacedTool is not None
    assert ToolNameResolution is not None
    assert MCPAttachOptions is not None
    assert MCPAttachResult is not None
    assert MCPDetachResult is not None


def test_mcp_aggregator_mro_is_preserved() -> None:
    assert MCPAggregator.__mro__ == (MCPAggregator, ContextDependent, object)


def test_moved_models_preserve_runtime_type_hints() -> None:
    status_hints = get_type_hints(ServerStatus)
    assert "server_name" in status_hints
    assert "transport_channels" in status_hints
    assert "app_integration_config" in status_hints

    stats_hints = get_type_hints(ServerStats)
    assert "call_counts" in stats_hints
    assert "last_call_at" in stats_hints

    status = ServerStatus(server_name="demo")
    assert status.server_name == "demo"


@pytest.mark.asyncio
async def test_get_resource_self_dispatches_through_execute_resource_read() -> None:
    calls: list[tuple[str, str, str]] = []

    class _OverrideAggregator(MCPAggregator):
        def __init__(self) -> None:
            super().__init__(
                server_names=["demo"],
                connection_persistence=False,
                context=Context(),
            )
            self.initialized = True

        async def _execute_resource_read(
            self,
            server_name: str,
            *,
            uri: str,
            operation_type: str,
            method_name: str,
            noun: str,
            extra_args: dict[str, Any] | None = None,
            cache_mode: Any = None,
        ) -> ReadResourceResult:
            del noun, extra_args, cache_mode
            calls.append((server_name, uri, method_name))
            return ReadResourceResult(
                contents=[
                    TextResourceContents(
                        uri=uri,
                        text="ok",
                        mime_type="text/plain",
                    )
                ]
            )

    aggregator = _OverrideAggregator()
    result = await aggregator.get_resource("resource://demo/item", server_name="demo")

    assert calls == [("demo", "resource://demo/item", "read_resource")]
    assert len(result.contents) == 1


@pytest.mark.asyncio
async def test_extracted_prompts_use_mcp_aggregator_logger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[tuple[str, str]] = []

    class _RecordingLogger:
        def debug(self, message: str, *args: object, **kwargs: object) -> None:
            del args, kwargs
            messages.append(("debug", message))

        def info(self, message: str, *args: object, **kwargs: object) -> None:
            del args, kwargs
            messages.append(("info", message))

        def error(self, message: str, *args: object, **kwargs: object) -> None:
            del args, kwargs
            messages.append(("error", message))

    aggregator = MCPAggregator(
        server_names=[],
        connection_persistence=False,
        context=Context(),
    )
    aggregator.initialized = True
    monkeypatch.setattr(mcp_aggregator, "logger", _RecordingLogger())

    result = await aggregator.get_prompt("missing-prompt")

    assert result.messages == []
    assert any(
        level == "debug" and "Searching for prompt 'missing-prompt' using cache" in msg
        for level, msg in messages
    )
    assert any(
        level == "info" and "Prompt 'missing-prompt' not found on any server" in msg
        for level, msg in messages
    )
