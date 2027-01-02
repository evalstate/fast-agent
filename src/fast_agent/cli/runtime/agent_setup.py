"""Agent setup and execution branch logic for CLI runtime requests."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import AsyncExitStack, suppress
from copy import copy
from enum import Enum
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

import typer

from fast_agent.cli.commands.server_helpers import register_runtime_servers
from fast_agent.commands.model_capabilities import resolve_reasoning_effort
from fast_agent.core.card_tool_attachment import load_and_attach_card_tool_agents
from fast_agent.core.exceptions import (
    AgentConfigError,
    PromptExitError,
    ServerInitializationError,
    walk_exception_chain,
)
from fast_agent.core.exit_status import block_fast_exit, exit_status, mark_exit_ready
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.reasoning_effort import reasoning_setting_telemetry_value
from fast_agent.mcp.connect_targets import redact_mcp_url
from fast_agent.session.locking import SessionCheckpointBusyError
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.interactive_diagnostics import write_interactive_trace
from fast_agent.ui.startup_screen import restore_startup_screen, startup_screen
from fast_agent.utils.commandline import join_commandline
from fast_agent.utils.text import strip_casefold, strip_to_none
from fast_agent.utils.transports import uses_mcp_remote_transport, uses_protocol_stdio

from .harness_startup import (
    resume_bootstrap_model as _resume_bootstrap_model,
)
from .harness_startup import run_cli_flow, run_parallel_cli_flow
from .model_bootstrap import (
    agent_config_defines_startup_model as _agent_config_defines_startup_model,
)
from .model_bootstrap import (
    explicit_agent_cards_define_startup_model as _explicit_agent_cards_define_startup_model,
)
from .model_bootstrap import (
    last_used_model_reference as _last_used_model_reference,
)
from .model_bootstrap import (
    load_request_settings as _load_request_settings,
)
from .model_bootstrap import (
    persist_model_picker_last_used_selection as _persist_model_picker_last_used_selection,
)
from .model_bootstrap import (
    resolve_model_picker_initial_selection as _resolve_model_picker_initial_selection,
)
from .model_bootstrap import (
    select_model_from_picker as _select_model_from_picker,
)
from .model_bootstrap import (
    settings_model_references as _settings_model_references,
)
from .model_bootstrap import (
    should_prompt_for_model_picker as _should_prompt_for_model_picker,
)
from .model_bootstrap import (
    should_prompt_for_unpinned_system_default as _should_prompt_for_unpinned_system_default,
)
from .model_bootstrap import (
    system_default_reference_is_missing as _system_default_reference_is_missing,
)
from .one_shot import cli_runtime_quiet, run_fanout_one_shot_payload
from .one_shot import run_one_shot_payload as _run_one_shot_payload
from .output_paths import (
    build_fan_out_result_paths as _build_fan_out_result_paths,
)
from .output_paths import (
    build_result_file_with_suffix as _build_result_file_with_suffix,
)
from .output_paths import split_requested_models
from .request_builders import resolve_default_instruction
from .runner import consume_runner_ctrl_c_cancel, listen_for_plain_repl_interrupts
from .session_resume import (
    find_last_assistant_text as _find_last_assistant_text,
)
from .session_resume import (
    resume_session_id as _resume_session_id,
)
from .session_resume import (
    resume_session_if_requested,
)
from .session_resume import (
    validate_resume_request as _validate_resume_request,
)
from .shell_cwd_preflight import (
    apply_shell_cwd_policy_preflight as _apply_shell_cwd_policy_preflight,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mcp_types import ContentBlock

    from fast_agent.config import Settings
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.harness import HarnessSession
    from fast_agent.mcp.failures import MCPFailure
    from fast_agent.mcp_server_registry import ServerRegistry
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.types import PromptMessageExtended

    from .run_request import AgentRunRequest

logger = get_logger(__name__)

__all__ = [
    "_agent_config_defines_startup_model",
    "_build_result_file_with_suffix",
    "_find_last_assistant_text",
    "_last_used_model_reference",
]


async def _resume_session_if_requested(agent_app: Any, request: AgentRunRequest) -> None:
    await resume_session_if_requested(cast("AgentApp", agent_app), request)


def _validate_target_agent_name(fast, request: AgentRunRequest) -> None:
    if not request.target_agent_name:
        return
    if request.target_agent_name in fast.agents:
        return

    available_agents = ", ".join(sorted(fast.agents.keys()))
    typer.echo(
        (
            f"Error: Agent '{request.target_agent_name}' not found. "
            f"Available agents: {available_agents}"
        ),
        err=True,
    )
    raise typer.Exit(1)


def _select_loaded_card_agent(
    fast,
    request: AgentRunRequest,
    loaded_agent_names: list[str],
) -> str | None:
    if request.target_agent_name and request.target_agent_name in fast.agents:
        return request.target_agent_name
    if request.agent_name and request.agent_name in fast.agents:
        request.target_agent_name = request.agent_name
        return request.agent_name

    runnable_names: list[str] = []
    for name in loaded_agent_names:
        agent_data = fast.agents.get(name)
        if not agent_data or agent_data.get("tool_only", False):
            continue
        runnable_names.append(name)

    if len(runnable_names) != 1:
        return None

    selected_name = runnable_names[0]
    request.target_agent_name = selected_name
    return selected_name


def _set_cli_server_overlay_for_selected_agent(
    fast,
    request: AgentRunRequest,
    runtime_mcp_server_names: dict[str, tuple[str, ...]],
) -> None:
    if not request.server_list:
        return

    from fast_agent.agents.agent_types import AgentConfig

    selected_agent_data = None
    if request.target_agent_name and request.target_agent_name in fast.agents:
        selected_agent_data = fast.agents.get(request.target_agent_name)
    elif request.agent_name and request.agent_name in fast.agents:
        selected_agent_data = fast.agents.get(request.agent_name)

    if selected_agent_data is None:
        for agent_data in fast.agents.values():
            config = agent_data.get("config")
            if isinstance(config, AgentConfig) and config.default:
                selected_agent_data = agent_data
                break

    if selected_agent_data is None and fast.agents:
        for agent_data in fast.agents.values():
            if not agent_data.get("tool_only", False):
                selected_agent_data = agent_data
                break

    if selected_agent_data:
        config = selected_agent_data.get("config")
        if isinstance(config, AgentConfig):
            runtime_mcp_server_names[config.name] = tuple(request.server_list)


def _build_transient_result_messages(
    request_messages: str | "PromptMessageExtended" | list["PromptMessageExtended"],
    response: "PromptMessageExtended",
) -> list["PromptMessageExtended"]:
    from fast_agent.types import normalize_to_extended_list

    export_messages = [
        message.model_copy(deep=True) for message in normalize_to_extended_list(request_messages)
    ]
    export_messages.append(response.model_copy(deep=True))
    return export_messages


def _cli_attachment_token(source: str) -> str:
    from fast_agent.ui.prompt.attachment_tokens import (
        build_local_attachment_token,
        build_remote_attachment_token,
    )

    parsed = urlparse(source)
    if strip_casefold(parsed.scheme) in {"http", "https"}:
        return build_remote_attachment_token(source)
    return build_local_attachment_token(source)


async def _resolve_cli_attachment_blocks(
    resolver_agent: Any,
    attachments: list[str] | None,
) -> list["ContentBlock"]:
    if not attachments:
        return []

    from fast_agent.ui.prompt.resource_mentions import parse_mentions, resolve_mentions

    parsed = parse_mentions(" ".join(_cli_attachment_token(source) for source in attachments))
    try:
        resolved = await resolve_mentions(resolver_agent, parsed)
    except Exception as exc:
        typer.echo(f"Error resolving --attach: {exc}", err=True)
        raise typer.Exit(1) from exc
    return resolved.resources


async def _expand_cli_tool_mentions(
    agent_obj: Any,
    messages: list["PromptMessageExtended"],
) -> None:
    from fast_agent.ptc.mentions import ToolMentionError, expand_agent_tool_mentions

    try:
        for message in messages:
            if message.role == "user":
                await expand_agent_tool_mentions(agent_obj, message)
    except ToolMentionError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


async def _build_cli_message_payload(
    agent_obj: Any,
    message: str,
    attachments: list[str] | None,
) -> str | "PromptMessageExtended":
    from mcp_types import TextContent

    from fast_agent.types import PromptMessageExtended

    blocks = await _resolve_cli_attachment_blocks(agent_obj, attachments)
    payload = PromptMessageExtended(
        role="user",
        content=[TextContent(type="text", text=message), *blocks],
    )
    await _expand_cli_tool_mentions(agent_obj, [payload])
    return payload if len(payload.content) > 1 else message


async def _build_cli_prompt_file_payload(
    agent_obj: Any,
    prompt: list["PromptMessageExtended"],
    attachments: list[str] | None,
) -> list["PromptMessageExtended"]:
    blocks = await _resolve_cli_attachment_blocks(agent_obj, attachments)
    prompt_with_attachments = [message.model_copy(deep=True) for message in prompt]
    await _expand_cli_tool_mentions(agent_obj, prompt_with_attachments)
    if not blocks:
        return prompt_with_attachments

    for message in reversed(prompt_with_attachments):
        if message.role == "user":
            message.content.extend(blocks)
            return prompt_with_attachments

    typer.echo(
        "Error: --attach requires the prompt file to contain at least one user message.",
        err=True,
    )
    raise typer.Exit(1)


def _response_was_persisted(
    history_before: list["PromptMessageExtended"],
    history_after: list["PromptMessageExtended"],
    response: "PromptMessageExtended",
) -> bool:
    if len(history_after) <= len(history_before):
        return False

    last_message = history_after[-1]
    return (
        last_message.role == response.role
        and last_message.last_text() == response.last_text()
        and last_message.stop_reason == response.stop_reason
    )


async def _save_result_history(
    agent_app: Any,
    *,
    agent_name: str,
    output_path: Path,
    messages_override: list["PromptMessageExtended"] | None = None,
) -> None:
    from fast_agent.history.history_exporter import HistoryExporter
    from fast_agent.mcp.prompt_serialization import save_messages, to_json_bytes
    from fast_agent.ptc.vocabulary import PTC_VOCABULARY_META
    from fast_agent.tools.tool_surface import ToolExposure, ToolSurfaceProvider

    output_path.parent.mkdir(parents=True, exist_ok=True)
    agent_obj = agent_app._agent(agent_name)
    if output_path.suffix.casefold() == ".json" and isinstance(agent_obj, ToolSurfaceProvider):
        surface = await agent_obj.tool_surface()
        if surface.programmatic is not None:
            # Record the actual surface even when the model never calls the code tool.
            messages = (
                messages_override if messages_override is not None else agent_obj.message_history
            )
            payload = to_json_bytes(
                messages,
                metadata={
                    PTC_VOCABULARY_META: surface.programmatic.vocabulary,
                    "ptc_functions": [
                        tool.python_name for tool in surface.exposed(ToolExposure.PROGRAMMATIC)
                    ],
                    "ptc_deferred_functions": [
                        tool.python_name for tool in surface.programmatic_functions(deferred=True)
                    ],
                },
            )
            await asyncio.to_thread(output_path.write_bytes, payload)
            return
    if messages_override is not None:
        save_messages(messages_override, str(output_path))
        return

    await HistoryExporter.save(agent_obj, str(output_path))


async def _export_result_histories(
    agent_app: Any,
    request: AgentRunRequest,
    *,
    fan_out_agent_names: list[str] | None = None,
    transient_messages_by_agent: Mapping[str, list["PromptMessageExtended"]] | None = None,
) -> None:
    if not request.result_file:
        return

    try:
        if fan_out_agent_names and request.target_agent_name is None:
            for agent_name, output_path in _build_fan_out_result_paths(
                request.result_file,
                fan_out_agent_names,
            ):
                await _save_result_history(
                    agent_app,
                    agent_name=agent_name,
                    output_path=output_path,
                    messages_override=(
                        transient_messages_by_agent.get(agent_name)
                        if transient_messages_by_agent is not None
                        else None
                    ),
                )
            return

        selected_agent = agent_app._agent(request.target_agent_name)
        await _save_result_history(
            agent_app,
            agent_name=selected_agent.name,
            output_path=Path(request.result_file),
            messages_override=(
                transient_messages_by_agent.get(selected_agent.name)
                if transient_messages_by_agent is not None
                else None
            ),
        )
    except Exception as exc:
        typer.echo(f"Error exporting result file: {exc}", err=True)
        raise typer.Exit(1) from exc


def _enable_atif_child_capture(agent_app: Any, request: AgentRunRequest) -> None:
    if request.trajectory_output is None:
        return
    from fast_agent.agents.llm_agent import LlmAgent

    for agent in agent_app.registered_agents().values():
        if isinstance(agent, LlmAgent):
            agent.enable_subagent_trajectory_capture()
            if not agent.config.use_history:
                agent.config.save_trajectory = True


def _current_session_id(
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
) -> str | None:
    if harness_session is not None:
        return harness_session.id
    if session_manager is not None and session_manager.current_session is not None:
        return session_manager.current_session.session_id
    return None


def _live_atif_session_id(
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
) -> str:
    return _current_session_id(session_manager, harness_session) or f"run_{uuid.uuid4().hex}"


def _live_atif_model_metadata(
    agent_obj: Any, request: AgentRunRequest
) -> tuple[str | None, str | None]:
    llm = agent_obj.llm
    if llm is None:
        return request.model, None
    return llm.model_name or request.model, llm.provider.config_name


def _live_atif_session_dir(
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
) -> Path | None:
    if harness_session is not None and harness_session.session_manager is not None:
        session = harness_session.session_manager.current_session
        return None if session is None else session.directory
    if session_manager is None or session_manager.current_session is None:
        return None
    return session_manager.current_session.directory


async def _live_atif_tool_definitions(agent_obj: Any) -> list[dict[str, object]] | None:
    from fast_agent.agents.llm_decorator import LlmDecorator

    # Export the in-memory model tool catalog without recontacting attached MCP servers.
    # The cached listing also composes local/runtime tools and workflow child tools.
    if isinstance(agent_obj, LlmDecorator):
        listed = await agent_obj._list_cached_tools()
    else:
        listed = await agent_obj.list_tools()
    definitions: list[dict[str, object]] = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in listed.tools
    ]
    return definitions or None


async def _build_live_atif_source(
    agent_obj: Any,
    agent_name: str,
    request: AgentRunRequest,
    *,
    session_id: str | Callable[[], str],
    session_dir: Path | None,
    transient_messages: list[PromptMessageExtended] | None,
    extra: dict[str, Any] | Callable[[], dict[str, Any] | None] | None = None,
    include_child_trajectories: bool = False,
) -> Any | None:
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.session.trace_export_atif import AtifRunSource, live_export_history

    messages = live_export_history(
        list(agent_obj.message_history),
        transient_messages,
        session_dir,
        agent_name,
    )
    if not messages:
        return None
    resolved_session_id = session_id if isinstance(session_id, str) else session_id()
    resolved_extra = extra if extra is None or isinstance(extra, dict) else extra()
    model_name, provider = _live_atif_model_metadata(agent_obj, request)
    reasoning = resolve_reasoning_effort(agent_obj.llm)
    return AtifRunSource(
        session_id=resolved_session_id,
        agent_name=agent_name,
        model_name=model_name,
        provider=provider,
        history=messages,
        message_timestamps=tuple(message.timestamp for message in messages),
        parent_session_dir=session_dir,
        tool_definitions=await _live_atif_tool_definitions(agent_obj),
        extra=resolved_extra,
        system_prompt=agent_obj.instruction,
        reasoning_effort=reasoning_setting_telemetry_value(reasoning),
        transient_child_trajectories=(
            agent_obj.subagent_trajectory_records
            if include_child_trajectories and isinstance(agent_obj, LlmAgent)
            else ()
        ),
    )


async def _export_live_atif_trajectory(
    agent_app: Any,
    request: AgentRunRequest,
    *,
    transient_messages_by_agent: Mapping[str, list[PromptMessageExtended]] | None,
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
    termination_error: BaseException | None = None,
    fan_out_agent_names: list[str] | None = None,
) -> None:
    if request.trajectory_output is None:
        return

    if fan_out_agent_names is not None:
        await _export_parallel_atif_trajectory(
            agent_app,
            request,
            fan_out_agent_names,
            transient_messages_by_agent=transient_messages_by_agent,
            session_manager=session_manager,
            harness_session=harness_session,
        )
        return

    from fast_agent.session.trace_export_atif import build_atif_trajectory, write_atif_trajectory

    agent_obj = agent_app._agent(request.target_agent_name)

    def _build_extra() -> dict[str, Any] | None:
        if termination_error is None:
            return None
        return {
            "termination": {
                "status": (
                    "cancelled"
                    if isinstance(termination_error, (asyncio.CancelledError, KeyboardInterrupt))
                    else "error"
                ),
                "error_type": type(termination_error).__name__,
                "message": str(termination_error),
            }
        }

    source = await _build_live_atif_source(
        agent_obj,
        agent_obj.name,
        request,
        session_id=lambda: (
            request.atif_session_id or _live_atif_session_id(session_manager, harness_session)
        ),
        session_dir=_live_atif_session_dir(session_manager, harness_session),
        transient_messages=(
            transient_messages_by_agent.get(agent_obj.name)
            if transient_messages_by_agent is not None
            else None
        ),
        extra=_build_extra,
        include_child_trajectories=True,
    )
    if source is None:
        return
    write_atif_trajectory(
        build_atif_trajectory(source),
        request.trajectory_output.expanduser().resolve(),
    )


async def _export_parallel_atif_trajectory(
    agent_app: Any,
    request: AgentRunRequest,
    fan_out_agent_names: list[str],
    *,
    transient_messages_by_agent: Mapping[str, list[PromptMessageExtended]] | None,
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
) -> None:
    if request.trajectory_output is None:
        return
    from fast_agent.session.trace_export_atif import (
        build_atif_fanout_trajectory,
        write_atif_trajectory,
    )

    session_id = request.atif_session_id or _live_atif_session_id(session_manager, harness_session)
    session_dir = _live_atif_session_dir(session_manager, harness_session)
    sources = []
    for agent_name in fan_out_agent_names:
        source = await _build_live_atif_source(
            agent_app._agent(agent_name),
            agent_name,
            request,
            session_id=session_id,
            session_dir=session_dir,
            transient_messages=(
                transient_messages_by_agent.get(agent_name)
                if transient_messages_by_agent is not None
                else None
            ),
        )
        if source is not None:
            sources.append(source)
    if not sources:
        return
    trajectory = build_atif_fanout_trajectory(session_id=session_id, sources=sources)
    write_atif_trajectory(trajectory, request.trajectory_output.expanduser().resolve())


async def _export_failed_one_shot_atif(
    agent_app: Any,
    agent_obj: Any,
    prompt_payload: str | PromptMessageExtended | list[PromptMessageExtended],
    request: AgentRunRequest,
    *,
    history_before: list[PromptMessageExtended],
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
    error: BaseException,
) -> None:
    if request.trajectory_output is None:
        return
    from fast_agent.agents.tool_agent import ToolAgent
    from fast_agent.types import normalize_to_extended_list

    new_history = agent_obj.message_history[len(history_before) :]
    if isinstance(agent_obj, ToolAgent) and agent_obj.last_turn_messages:
        messages = [message.model_copy(deep=True) for message in agent_obj.last_turn_messages]
    else:
        from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL

        if any(
            FAST_AGENT_COMPACTION_CHANNEL in (message.channels or {})
            for message in agent_obj.message_history
        ):
            # History length is not monotonic across compaction. Do not slice by
            # the pre-turn length or fabricate a duplicate prompt on cancellation.
            messages = []
        else:
            messages = [
                *(
                    message.model_copy(deep=True)
                    for message in normalize_to_extended_list(prompt_payload)
                ),
                *(message.model_copy(deep=True) for message in new_history),
            ]
    await _export_live_atif_trajectory(
        agent_app,
        request,
        transient_messages_by_agent={agent_obj.name: messages},
        session_manager=session_manager,
        harness_session=harness_session,
        termination_error=error,
    )


async def _run_one_shot_with_failed_atif(
    agent_app: Any,
    agent_obj: Any,
    prompt_payload: str | PromptMessageExtended | list[PromptMessageExtended],
    request: AgentRunRequest,
    structured_source: Any,
    *,
    history_before: list[PromptMessageExtended],
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
) -> PromptMessageExtended:
    try:
        return await _run_one_shot_payload(
            agent_obj,
            prompt_payload,
            request,
            structured_source,
            agent_app=agent_app,
            harness_session=harness_session,
        )
    except BaseException as exc:
        try:
            await _export_failed_one_shot_atif(
                agent_app,
                agent_obj,
                prompt_payload,
                request,
                history_before=history_before,
                session_manager=session_manager,
                harness_session=harness_session,
                error=exc,
            )
        except Exception as export_exc:
            logger.warning(
                "Failed-run ATIF export failed",
                data={"error_type": type(export_exc).__name__, "error": str(export_exc)},
            )
        raise


async def _export_requested_outputs(
    agent_app: Any,
    request: AgentRunRequest,
    *,
    transient_messages_by_agent: Mapping[str, list[PromptMessageExtended]] | None,
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
    fan_out_agent_names: list[str] | None = None,
    trace_failure: Exception | None = None,
) -> None:
    """Export result history and ATIF independently.

    A failure in one artifact must not prevent the other artifact from being
    attempted. The first failure remains primary after both attempts finish.
    """

    async def export_result_history() -> None:
        await _export_result_histories(
            agent_app,
            request,
            fan_out_agent_names=fan_out_agent_names,
            transient_messages_by_agent=transient_messages_by_agent,
        )

    async def export_atif() -> None:
        await _export_live_atif_trajectory(
            agent_app,
            request,
            transient_messages_by_agent=transient_messages_by_agent,
            session_manager=session_manager,
            harness_session=harness_session,
            fan_out_agent_names=fan_out_agent_names,
        )

    failures: list[Exception] = [trace_failure] if trace_failure is not None else []
    exporters = (
        ("result_history", export_result_history),
        ("atif", export_atif),
    )
    for artifact, exporter in exporters:
        logger.debug(
            "CLI artifact export started",
            data={"artifact": artifact},
        )
        try:
            await exporter()
        except Exception as exc:
            failures.append(exc)
            logger.warning(
                "CLI artifact export failed",
                data={
                    "artifact": artifact,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
        else:
            logger.debug(
                "CLI artifact export succeeded",
                data={"artifact": artifact},
            )
    if failures:
        raise failures[0]


async def _build_one_shot_prompt_payload(
    agent_obj: Any, request: AgentRunRequest
) -> str | PromptMessageExtended | list[PromptMessageExtended]:
    if request.message is not None:
        return await _build_cli_message_payload(agent_obj, request.message, request.attachments)

    from fast_agent.mcp.prompts.prompt_load import load_prompt

    assert request.prompt_file is not None
    return await _build_cli_prompt_file_payload(
        agent_obj, load_prompt(request.prompt_file), request.attachments
    )


async def _run_single_one_shot(
    agent_app: Any,
    request: AgentRunRequest,
    structured_source: Any,
    *,
    session_manager: SessionManager | None,
    harness_session: HarnessSession | None,
) -> tuple[PromptMessageExtended, dict[str, list[PromptMessageExtended]] | None]:
    agent_obj = agent_app._agent(request.target_agent_name)
    history_before = [message.model_copy(deep=True) for message in agent_obj.message_history]
    prompt_payload = await _build_one_shot_prompt_payload(agent_obj, request)
    response = await _run_one_shot_with_failed_atif(
        agent_app,
        agent_obj,
        prompt_payload,
        request,
        structured_source,
        history_before=history_before,
        session_manager=session_manager,
        harness_session=harness_session,
    )
    return response, _transient_result_messages_if_needed(
        agent_obj, request, history_before, prompt_payload, response
    )


async def _run_cli_flow(
    agent_app: Any,
    request: AgentRunRequest,
    fan_out_agent_names: list[str] | None = None,
    *,
    session_manager: SessionManager | None = None,
    harness_session: HarnessSession | None = None,
) -> None:
    from fast_agent.session.session_manager import SessionManager as ConcreteSessionManager
    from fast_agent.trace import TraceError, capture_run

    _enable_atif_child_capture(agent_app, request)

    # Allow interactive prompt startup checks to honor per-run CLI override policy.
    agent_app.missing_shell_cwd_policy_override = request.missing_shell_cwd_policy
    try:
        from fast_agent.llm.structured_schema import load_structured_schema_source

        structured_source = (
            load_structured_schema_source(
                json_schema=request.json_schema,
                schema_model=request.schema_model,
            )
            if request.json_schema is not None or request.schema_model is not None
            else None
        )
    except ValueError as exc:
        restore_startup_screen()
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    if harness_session is None:
        await _resume_session_if_requested(agent_app, request)

    # Warn once, after resume has resolved the actual agent and PTC policy.
    if os.name == "nt" and not request.quiet:
        targets = fan_out_agent_names or [request.target_agent_name]
        if any(getattr(agent_app.resolve_agent(name), "ptc_enabled", False) for name in targets):
            warning = "PTC is experimental on Windows. Use --no-ptc to disable it."
            if request.is_repl and not cli_runtime_quiet(request):
                from fast_agent.ui.startup_notices import queue_startup_warning

                queue_startup_warning(warning)
            else:
                typer.echo(f"Warning: {warning}", err=True)

    default_name = "parallel" if fan_out_agent_names is not None else request.agent_name or "agent"
    transient_messages_by_agent = None
    one_shot_response = None
    completed = False
    trace_failure = None
    if request.atif2_output is not None:
        request.atif_session_id = _live_atif_session_id(session_manager, harness_session)
    try:
        async with (
            capture_run(
                request.atif2_output,
                agent_name=request.target_agent_name or default_name,
                session_id=request.atif_session_id,
                exclude_tool_errors=request.atif2_exclude_tool_errors,
                parent=request.atif_parent,
            ) as capture,
            AsyncExitStack() as stack,
        ):
            if capture is not None:
                from fast_agent.session.subagent_runs import trace_active_hc_worker

                manager = session_manager or (
                    harness_session.session_manager if harness_session is not None else None
                )
                trace_active_hc_worker(manager)
                if isinstance(manager, ConcreteSessionManager):
                    stack.enter_context(manager.advertise_trace(capture.context))
            if request.is_repl:
                if cli_runtime_quiet(request):
                    listen_for_plain_repl_interrupts(stack)
                elif request.server_list:
                    from fast_agent.commands.handlers.mcp_runtime import startup_connect_summaries
                    from fast_agent.ui.startup_notices import queue_startup_notice

                    agent = agent_app._agent(request.target_agent_name)
                    for summary in await startup_connect_summaries(agent, request.server_list):
                        queue_startup_notice(summary)
                # A normal UI exit must not mark the run failed or mask a writer error.
                with suppress(PromptExitError):
                    await _run_interactive_with_interrupt_recovery(
                        agent_app,
                        request,
                        session_manager=session_manager,
                        harness_session=harness_session,
                    )
            elif fan_out_agent_names is not None:
                transient_messages_by_agent = await _run_parallel_one_shot(agent_app, request)
            else:
                one_shot_response, transient_messages_by_agent = await _run_single_one_shot(
                    agent_app,
                    request,
                    structured_source,
                    session_manager=session_manager,
                    harness_session=harness_session,
                )
            completed = True
    except TraceError as exc:
        if not completed:
            raise
        # Finalization failed after execution. Still attempt both independent exports.
        trace_failure = exc
    except BaseException as exc:
        # Single one-shots already attempted v1 with their transient prompt.
        if request.trajectory_output and (request.is_repl or fan_out_agent_names is not None):
            try:
                await _export_live_atif_trajectory(
                    agent_app,
                    request,
                    transient_messages_by_agent=None,
                    session_manager=session_manager,
                    harness_session=harness_session,
                    fan_out_agent_names=fan_out_agent_names,
                    termination_error=exc,
                )
            except Exception as export_exc:
                logger.warning(
                    "Failed-run ATIF export failed", data={"error_type": type(export_exc).__name__}
                )
        raise

    await _export_requested_outputs(
        agent_app,
        request,
        transient_messages_by_agent=transient_messages_by_agent,
        session_manager=session_manager,
        harness_session=harness_session,
        fan_out_agent_names=fan_out_agent_names,
        trace_failure=trace_failure,
    )
    if one_shot_response is not None and one_shot_response.stop_reason == LlmStopReason.ERROR:
        raise typer.Exit(1)
    mark_exit_ready("outputs")
    if request.is_repl:
        raise PromptExitError("User requested to exit fast-agent session")


async def _run_interactive_with_interrupt_recovery(
    agent_app: Any,
    request: AgentRunRequest,
    *,
    session_manager: "SessionManager | None" = None,
    harness_session: "HarnessSession | None" = None,
) -> None:
    ctrl_c_exit_window_seconds = 2.0
    ctrl_c_deadline: float | None = None

    while True:
        try:
            write_interactive_trace("cli.interactive.enter", agent=request.target_agent_name)
            await agent_app.interactive(
                agent_name=request.target_agent_name,
                session_manager=session_manager,
                harness_session=harness_session,
                live=request.live,
                live_mode=request.live_mode,
            )
            task = asyncio.current_task()
            if task is not None and task.cancelling() > 0:
                raise asyncio.CancelledError
            write_interactive_trace("cli.interactive.return", agent=request.target_agent_name)
            return
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if not consume_runner_ctrl_c_cancel(task):
                raise
            write_interactive_trace(
                "cli.interactive.cancelled_error",
                agent=request.target_agent_name,
            )
            await asyncio.sleep(0)
        except KeyboardInterrupt:
            now = time.monotonic()
            exiting = ctrl_c_deadline is not None and now <= ctrl_c_deadline
            write_interactive_trace(
                "cli.interactive.keyboard_interrupt",
                agent=request.target_agent_name,
                had_deadline=ctrl_c_deadline is not None,
                exiting=exiting,
            )
            if exiting:
                typer.echo("Second Ctrl+C received; exiting fast-agent.", err=True)
                raise PromptExitError("User requested to exit fast-agent session") from None

            ctrl_c_deadline = now + ctrl_c_exit_window_seconds
            typer.echo(
                "Interrupted operation; returning to fast-agent prompt. "
                "Press Ctrl+C again within 2 seconds to exit.",
                err=True,
            )


def _transient_result_messages_if_needed(
    agent_obj: Any,
    request: AgentRunRequest,
    history_before: list[PromptMessageExtended],
    prompt_payload: str | PromptMessageExtended | list[PromptMessageExtended],
    response: PromptMessageExtended,
) -> dict[str, list[PromptMessageExtended]] | None:
    if not request.result_file and request.trajectory_output is None:
        return None
    if _response_was_persisted(history_before, agent_obj.message_history, response):
        return None
    from fast_agent.agents.tool_agent import ToolAgent

    if isinstance(agent_obj, ToolAgent) and agent_obj.last_turn_messages:
        return {
            agent_obj.name: [
                message.model_copy(deep=True) for message in agent_obj.last_turn_messages
            ]
        }
    return {agent_obj.name: _build_transient_result_messages(prompt_payload, response)}


async def _pick_startup_model(request: AgentRunRequest, settings: Settings) -> str:
    from fast_agent.ui.model_picker_state import StartupSession

    initial = _resolve_model_picker_initial_selection(settings=settings)
    choice = await _select_model_from_picker(
        request,
        config_payload=settings.model_dump(),
        initial_provider=initial.provider,
        initial_model_spec=initial.model_spec,
    )
    if isinstance(choice, StartupSession):
        # Pin the displayed journal so a reused ID cannot redirect resume.
        request.force_model_picker = False
        request.resume = choice.session_id
        request.resume_instance = choice.instance
        request.model = await _resume_bootstrap_model(request)
        if request.model is None and request.resume_instance is not None:
            # Older imports had no route. The pinned picker offers models only.
            return await _pick_startup_model(request, settings)
        return "session resumption"

    request.model = choice
    _persist_model_picker_last_used_selection(request, settings=settings, model_spec=choice)
    return "model picker"


class _StartupAction(Enum):
    ACP_SETUP = "acp_setup"


async def _select_startup_model_if_needed(request: AgentRunRequest) -> str | _StartupAction | None:
    if request.force_model_picker:
        settings = _load_request_settings(request)
        if not _should_prompt_for_model_picker(request):
            raise AgentConfigError(
                "Interactive model picker requires a terminal.",
                "Pass an explicit model with --model <model> when running non-interactively.",
            )
        return await _pick_startup_model(request, settings)

    if request.model is not None and (request.resume is None or "," in request.model):
        return None

    if request.resume is not None:
        request.model = await _resume_bootstrap_model(request)
        if request.resume_model_override:
            return None  # The CLI supplied the replacement, not the snapshot.
        # A saved model wins at hydration. Older imports without one still
        # need the normal configured default or an interactive picker.
        if request.model is not None or request.resume_instance is None:
            return "session resumption"

    from fast_agent.integrations.hc_children import is_hc_child_terminal

    settings = _load_request_settings(request)
    hc_child = await asyncio.to_thread(is_hc_child_terminal)
    can_prompt_for_model = not hc_child and _should_prompt_for_model_picker(request)
    startup_model_defined_by_card = _explicit_agent_cards_define_startup_model(
        request,
        model_references=settings.model_references,
        system_default_requires_explicit=(
            (can_prompt_for_model or hc_child)
            and _system_default_reference_is_missing(_settings_model_references(settings))
        ),
    )
    from fast_agent.core.model_resolution import resolve_model_spec

    resolved_model = resolve_model_spec(
        context=None,
        model=request.model,
        default_model=settings.default_model,
        cli_model=request.model,
        model_references=settings.model_references,
    )

    needs_unpinned_default = not startup_model_defined_by_card and (
        _should_prompt_for_unpinned_system_default(settings, can_prompt=True)
    )

    if (
        hc_child
        and not startup_model_defined_by_card
        and (needs_unpinned_default or resolved_model.source is None)
    ):
        return await _resolve_hc_child_fallback_model(request, settings=settings)

    if can_prompt_for_model and needs_unpinned_default:
        return await _pick_startup_model(request, settings)

    if resolved_model.source is not None or startup_model_defined_by_card:
        return None

    if can_prompt_for_model:
        return await _pick_startup_model(request, settings)

    if request.resume_instance is not None:
        raise AgentConfigError(
            "This session has no saved model. Resume in a terminal to choose one, "
            "or add --model <model>."
        )

    # Only an absent model starts setup. An unresolved reference or a broken
    # card must still go through normal validation, not look like a clean start.
    if (
        request.mode == "serve"
        and request.transport == "acp"
        and not request.agent_cards
        and not request.card_tools
        and not request.model_base_url
        and strip_to_none(settings.default_model) is None
        and strip_to_none(os.getenv("FAST_AGENT_MODEL")) is None
    ):
        return _StartupAction.ACP_SETUP

    return None


async def _resolve_hc_child_fallback_model(
    request: AgentRunRequest,
    *,
    settings: Any,
) -> str:
    """Resolve a startup model for a headless ``hc`` child without opening a TUI picker."""
    from fast_agent.cli.runtime.hc_recovery import resolve_hc_parent_session

    hc_parent = await asyncio.to_thread(resolve_hc_parent_session, request)
    if hc_parent is not None and hc_parent.parent_model:
        request.model = hc_parent.parent_model
        return "hc parent session"

    last_used = _last_used_model_reference(_settings_model_references(settings))
    if last_used is not None:
        request.model = last_used
        return "last used model"

    raise AgentConfigError(
        "No model configured for headless hc child startup.",
        "Pass --model <provider.model> when launching fast-agent via hc run "
        "(or configure default_model).",
    )


def _serve_permissions_enabled(request: AgentRunRequest) -> bool:
    return request.permissions_enabled and not (
        request.no_home and request.mode == "serve" and request.transport != "acp"
    )


def _request_instruction(request: AgentRunRequest) -> str | None:
    if request.instruction is not None:
        return request.instruction
    return resolve_default_instruction(
        request.model,
        request.mode,
    )


def _configure_stdio_server_console(request: AgentRunRequest) -> None:
    if request.mode == "serve" and uses_protocol_stdio(request.transport):
        from fast_agent.ui.console import configure_console_stream

        configure_console_stream("stderr")


def _apply_cli_subagent_overrides(fast: Any, request: AgentRunRequest) -> None:
    """Apply CLI subagent policy after every generated or card agent is registered."""
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.core.subagent_policy import (
        SubagentRuntimePolicy,
        apply_subagent_runtime_policy,
    )

    policy = SubagentRuntimePolicy(
        enabled=request.subagents,
        model=request.subagent_model,
    )
    for agent_data in fast.agents.values():
        config = agent_data.get("config")
        if not isinstance(config, AgentConfig):
            continue
        apply_subagent_runtime_policy(
            config,
            policy,
            tool_only=bool(agent_data.get("tool_only", False)),
        )


def _apply_cli_image_gen_overrides(fast: Any, request: AgentRunRequest) -> None:
    """Apply CLI --image-gen / --image-gen-model overrides to registered agents."""
    from fast_agent.agents.agent_types import AgentConfig

    if request.image_gen is None and request.image_gen_model is None:
        return

    override: bool | str = (
        request.image_gen_model if request.image_gen_model is not None else bool(request.image_gen)
    )
    fast._cli_image_gen_override = override
    for agent_data in fast.agents.values():
        config = agent_data.get("config")
        if not isinstance(config, AgentConfig):
            continue
        if bool(agent_data.get("tool_only", False)):
            continue
        config.image_gen = override


def _build_fast_agent(request: AgentRunRequest):
    from fast_agent import FastAgent
    from fast_agent.constants import NONINTERACTIVE_ENVIRONMENT_INSTRUCTION

    runtime_quiet = request.mode == "serve" or cli_runtime_quiet(request)
    fast = FastAgent(
        name=request.name,
        config_path=request.config_path,
        ignore_unknown_args=True,
        parse_cli_args=False,
        quiet=runtime_quiet,
        skills_directory=request.skills_directory,
        home=request.home,
        workspace=request.workspace,
        no_home=request.no_home,
        isolated=request.isolated,
    )
    if request.atif2_output is not None:
        # Set this before Core.initialize can create a manager or install history hooks.
        fast._settings.session_history = request.atif2_with_session
    if request.resume is not None and request.allow_sessions and not fast._settings.session_history:
        raise AgentConfigError(
            "Cannot resume with session history disabled. Set session_history: true to resume."
        )
    if request.mode == "serve" or request.isolated:
        fast._settings._herdr_override = False
    else:
        fast._settings._herdr_interactive = request.is_repl
        # One-shot runs require an explicit --herdr even when a card or config opts in.
        fast._settings._herdr_override = request.herdr if request.is_repl else bool(request.herdr)
        fast._settings._herdr_worker_parent = request.herdr_worker_parent

    # Both CLI modes can overlap stdio handshakes. Only a live REPL can offer retry.
    if request.mode == "interactive" and not request.is_repl:
        fast._settings._mcp_startup_mode = "one-shot"
    elif request.mode == "interactive" and not runtime_quiet:
        fast._settings._mcp_startup_mode = "interactive"
    else:
        fast._settings._mcp_startup_mode = "strict"
    if not request.is_repl and not runtime_quiet and fast._settings.logger.show_chat:
        # Scrollback installs its own event-bus listener. Prevent the Rich dock
        # from painting during Core.initialize before scrollback owns stdout.
        fast._settings.logger.progress_display = False

    # --resume and explicit models skip the picker. Resolve the display before
    # Core.initialize starts Rich progress, using the instance's actual config.
    from fast_agent.ui.terminal_streams import supports_interactive_live

    screen = startup_screen.get()
    if (
        screen is not None
        and request.repl_live_mode(fast._settings.tui) == "fullscreen"
        and supports_interactive_live()
    ):
        screen.expecting_workbench = True

    if request.execution_mode in {"one_shot_message", "one_shot_prompt_file"}:
        fast.set_prompt_context({"env:noninteractive": NONINTERACTIVE_ENVIRONMENT_INSTRUCTION})
    return fast


def _apply_fast_args(
    fast: Any,
    request: AgentRunRequest,
    *,
    model_source_override: str | None = None,
) -> None:
    _validate_resume_request(request)
    if request.model:
        fast.args.model = request.model
    fast.args.model_base_url = request.model_base_url
    fast.args.resume_requested = request.resume is not None
    fast.args.resume_session_id = _resume_session_id(request)
    if model_source_override:
        fast.args.model_source_override = model_source_override
    fast.args.no_home = request.no_home
    fast.args.reload = request.reload
    fast.args.watch = request.watch
    fast.args.card_tools = request.card_tools
    fast.args.subagents = request.subagents
    fast.args.subagent_model = request.subagent_model
    fast.args.image_gen = request.image_gen
    fast.args.image_gen_model = request.image_gen_model
    fast.args.agent = request.target_agent_name or request.agent_name or "agent"


async def _apply_runtime_context_overrides(fast: Any, request: AgentRunRequest) -> None:
    if not (
        request.no_home
        or request.shell_runtime
        or request.no_shell
        or request.prefer_local_shell
        or request.acp_client_tools is not None
        or request.ptc is not None
        or request.ptc_search is not None
        or request.ptc_search_forced
    ):
        return

    await fast.app.initialize()
    config = fast.app.context.config
    if request.no_home and config is not None:
        config.session_history = False
    context = fast.app.context
    if request.shell_runtime:
        context.shell_runtime = True
    if request.no_shell:
        context.no_shell = True
    if request.prefer_local_shell and config is not None:
        config.shell_execution.prefer_local_shell = True
    if request.acp_client_tools is not None and config is not None:
        config.acp.use_client_tools = request.acp_client_tools
    if request.ptc is not None:
        context.ptc_enabled = request.ptc
    if request.ptc_search is not None:
        context.ptc_search = request.ptc_search
    if request.ptc_search_forced:
        context.ptc_search_forced = True


async def _add_cli_servers(fast: Any, request: AgentRunRequest) -> None:
    if request.startup_mcp_servers:
        for notice in request.mcp_startup_notices:
            typer.echo(notice, err=True)
        await register_runtime_servers(
            fast,
            request.startup_mcp_servers,
            owner=_cli_startup_owner(request),
        )


def _with_auto_connect_servers(request: AgentRunRequest, settings: Settings) -> AgentRunRequest:
    """Extend the CLI selection for this run, not the reusable request or resume command."""
    if settings.mcp is None:
        return request
    names = [
        name
        for name, server in settings.mcp.servers.items()
        if server.management == "client" and server.auto_connect and server.load_on_start
    ]
    if not names:
        return request

    selected = copy(request)
    selected.server_list = list(dict.fromkeys((request.server_list or []) + names))
    return selected


def _cli_startup_owner(request: AgentRunRequest) -> str:
    return "cli-startup" if request.mode == "interactive" else "cli-startup-serve"


def _card_defined_default_type(fast: Any) -> str | None:
    from fast_agent.agents.agent_types import AgentConfig

    for agent_data in fast.agents.values():
        config = agent_data.get("config")
        if isinstance(config, AgentConfig) and config.default:
            agent_type = agent_data.get("type")
            return str(agent_type) if agent_type is not None else None
    return None


def _define_card_fallback_agent(
    fast: Any,
    request: AgentRunRequest,
    instruction: str | None,
) -> None:
    @fast.agent(
        name="agent",
        instruction=instruction,
        servers=request.server_list or [],
        model=request.model,
        default=True,
    )
    async def default_fallback_agent() -> None:
        pass


def _configure_card_agents(
    fast: Any,
    request: AgentRunRequest,
    instruction: str | None,
) -> None:
    try:
        loaded_agent_names: list[str] = []
        if request.agent_cards:
            for card_source in request.agent_cards:
                loaded_agent_names.extend(fast.load_agents(card_source))
        if request.mode == "serve" and loaded_agent_names:
            request.managed_mcp_agent_names = list(dict.fromkeys(loaded_agent_names))

        explicit_default_type = _card_defined_default_type(fast)
        selected_loaded_agent = _select_loaded_card_agent(
            fast,
            request,
            loaded_agent_names,
        )
        if selected_loaded_agent:
            fast.args.agent = selected_loaded_agent

        if explicit_default_type is None and selected_loaded_agent is None:
            _define_card_fallback_agent(
                fast,
                request,
                instruction,
            )

        load_and_attach_card_tool_agents(
            fast,
            request.card_tools,
            preferred_agent_names=[request.target_agent_name, request.agent_name],
        )

        _validate_target_agent_name(fast, request)
        _apply_shell_cwd_policy_preflight(fast, request)
    except AgentConfigError as exc:
        fast._handle_error(exc)
        raise typer.Exit(1) from exc


def _default_managed_mcp_agent_names(fast: Any) -> list[str]:
    names = [
        name
        for name, agent_data in fast.agents.items()
        if not bool(agent_data.get("tool_only", False))
    ]
    return names or list(fast.agents.keys())


def _build_card_cli_agent(
    fast: Any,
    request: AgentRunRequest,
    instruction: str | None,
) -> Callable[[], Awaitable[None]]:
    _configure_card_agents(
        fast,
        request,
        instruction,
    )

    async def cli_agent() -> None:
        await run_cli_flow(
            fast,
            request,
            flow=_run_cli_flow,
            prepare=lambda: _set_cli_server_overlay_for_selected_agent(
                fast,
                request,
                fast.app.context.runtime_mcp_server_names,
            ),
        )

    return cli_agent


def _define_model_fanout_agents(
    fast: Any,
    models: list[str],
    request: AgentRunRequest,
    instruction: str | None,
) -> list[str]:
    fan_out_agents: list[str] = []
    for model_name in models:
        branch_agent_name = f"{model_name}"

        @fast.agent(
            name=branch_agent_name,
            instruction=instruction,
            servers=request.server_list or [],
            model=model_name,
        )
        async def model_agent() -> None:
            pass

        fan_out_agents.append(branch_agent_name)
    return fan_out_agents


def _define_parallel_fan_in_agent(fast: Any) -> None:
    from fast_agent.agents.llm_agent import LlmAgent

    class SilentFanInAgent(LlmAgent):
        async def show_assistant_message(self, *args, **kwargs):
            del args, kwargs

        def show_user_message(self, *args, **kwargs):
            del args, kwargs

    @fast.custom(
        SilentFanInAgent,
        name="aggregate",
        model="passthrough",
        instruction="You aggregate parallel outputs without displaying intermediate messages.",
    )
    async def aggregate() -> None:
        pass


def _define_parallel_agent(fast: Any, fan_out_agents: list[str]) -> None:
    @fast.parallel(
        name="parallel",
        fan_out=fan_out_agents,
        fan_in="aggregate",
        include_request=True,
        default=True,
    )
    async def parallel() -> None:
        pass


async def _run_parallel_target_one_shot(
    agent_app: Any,
    agent_obj: Any,
    request: AgentRunRequest,
    prompt_payload: Any,
) -> dict[str, list["PromptMessageExtended"]] | None:
    history_before = [message.model_copy(deep=True) for message in agent_obj.message_history]
    response = await _run_one_shot_payload(
        agent_obj, prompt_payload, request, None, agent_app=agent_app
    )
    if request.result_file and not _response_was_persisted(
        history_before,
        agent_obj.message_history,
        response,
    ):
        return {
            agent_obj.name: _build_transient_result_messages(
                prompt_payload,
                response,
            )
        }
    return None


async def _run_parallel_one_shot(
    agent_app: Any,
    request: AgentRunRequest,
) -> dict[str, list["PromptMessageExtended"]] | None:
    if request.target_agent_name:
        agent_obj = agent_app._agent(request.target_agent_name)
        prompt_payload = await _build_one_shot_prompt_payload(agent_obj, request)
        return await _run_parallel_target_one_shot(agent_app, agent_obj, request, prompt_payload)

    parallel_agent = agent_app.parallel
    prompt_payload = await _build_one_shot_prompt_payload(parallel_agent, request)
    await run_fanout_one_shot_payload(agent_app, parallel_agent, prompt_payload, request)
    return None


def _build_multi_model_cli_agent(
    fast: Any,
    request: AgentRunRequest,
    instruction: str | None,
) -> Callable[[], Awaitable[None]]:
    assert request.model is not None
    fan_out_agents = _define_model_fanout_agents(
        fast,
        split_requested_models(request.model),
        request,
        instruction,
    )
    _validate_target_agent_name(fast, request)
    _define_parallel_fan_in_agent(fast)
    _define_parallel_agent(fast, fan_out_agents)

    async def cli_agent() -> None:
        await run_parallel_cli_flow(
            fast,
            request,
            fan_out_agents,
            flow=_run_cli_flow,
        )

    return cli_agent


async def _run_initialized_agent_request(
    fast: Any,
    request: AgentRunRequest,
    *,
    instruction: str | None,
    serve_permissions_enabled: bool,
) -> None:
    if request.agent_cards or request.card_tools:
        cli_agent = _build_card_cli_agent(
            fast,
            request,
            instruction,
        )

    elif request.model and "," in request.model:
        cli_agent = _build_multi_model_cli_agent(
            fast,
            request,
            instruction,
        )

    else:

        @fast.agent(
            name=request.agent_name or "agent",
            instruction=instruction,
            servers=request.server_list or [],
            model=request.model,
            default=True,
        )
        async def cli_agent() -> None:
            await run_cli_flow(
                fast,
                request,
                flow=_run_cli_flow,
            )

        _validate_target_agent_name(fast, request)

    _apply_cli_subagent_overrides(fast, request)
    _apply_cli_image_gen_overrides(fast, request)

    if request.mode == "serve":
        await fast.app.initialize()
        _set_cli_server_overlay_for_selected_agent(
            fast,
            request,
            fast.app.context.runtime_mcp_server_names,
        )
        if request.managed_mcp_agent_names is None:
            request.managed_mcp_agent_names = _default_managed_mcp_agent_names(fast)
        await fast.start_server(
            transport=request.transport,
            host=request.host,
            port=request.port,
            instance_scope=request.instance_scope,
            permissions_enabled=serve_permissions_enabled,
            use_client_tools=request.acp_client_tools,
            managed_mcp_agent_names=request.managed_mcp_agent_names,
        )
    elif status := _early_workbench_status(fast, request):
        from fast_agent.ui.live.startup_workbench import startup_workbench

        model = request.model
        if not model and not request.agent_cards:
            model = fast.config.get("default_model")
        async with startup_workbench(
            default_agent=fast.args.agent, status=status, model=model, settings=fast._settings
        ) as startup:
            # The agent imports the MCP SDK even without configured servers. Keep
            # cold imports off the input loop, but create clients in the owning task.
            await asyncio.to_thread(import_module, "fast_agent.agents.mcp_agent")
            startup.capture_prompts()
            await cli_agent()
    else:
        # Unidentified servers may need the primary screen and ordinary stdin.
        screen = startup_screen.get()
        if screen is not None and screen.expecting_workbench:
            screen.fallback()
        await cli_agent()


def _early_workbench_status(fast: Any, request: AgentRunRequest) -> str | None:
    """Show a composer before agent setup when startup won't need stdin.

    Questions and browser authentication from MCP servers are answered inside
    the workbench. Servers we can't identify stay on the normal startup path.
    """
    screen = startup_screen.get()
    if screen is None or not screen.expecting_workbench:
        return None

    names = set(request.server_list or ())
    for agent in fast.agents.values():
        names.update(getattr(agent.get("config"), "servers", None) or ())

    registry = _server_registry(fast)
    configured = fast.config.get("mcp", {}).get("servers", {})
    connecting = False
    for name in names:
        server = (request.startup_mcp_servers or {}).get(name)
        if server is None and registry is not None:
            server = registry.get_server_config(name)
        config = server.model_dump() if server is not None else configured.get(name)
        if config is None:
            return None
        if config.get("load_on_start", True) and config.get("management") != "provider":
            connecting = True
    return "Connecting tools" if connecting else "Starting agent"


def _server_registry(fast: Any) -> ServerRegistry | None:
    """The core's server registry, or None once the core is disposed or never initialized."""
    try:
        return fast.app.context.server_registry
    except RuntimeError:
        return None


async def _rollback_cli_startup(fast: Any, request: AgentRunRequest) -> None:
    registry = _server_registry(fast)
    if registry is not None:
        for server_name in request.startup_mcp_servers or ():
            registry.remove_runtime(server_name, owner=_cli_startup_owner(request))
    with suppress(Exception):
        await fast.app.cleanup()


def _startup_server_input_ref(server_config) -> str:
    if server_config.url:
        return redact_mcp_url(server_config.url)
    if server_config.command:
        return join_commandline(
            [server_config.command, *(server_config.args or ())],
            syntax="posix",
        )
    return server_config.transport


def _classify_cli_mcp_failure(
    fast: Any,
    request: AgentRunRequest,
    cause: BaseException,
    *,
    allow_untyped_startup_registration: bool = False,
) -> MCPFailure | None:
    initialization_error = next(
        (
            error
            for error in walk_exception_chain(cause)
            if isinstance(error, ServerInitializationError) and error.server_name
        ),
        None,
    )
    startup_servers = request.startup_mcp_servers or {}
    if initialization_error is None and not (
        startup_servers and allow_untyped_startup_registration
    ):
        return None

    server_name = (
        initialization_error.server_name
        if initialization_error is not None
        else next(iter(startup_servers), None)
        if len(startup_servers) == 1
        else None
    )
    startup_config = startup_servers.get(server_name) if server_name else None
    if startup_config is not None:
        surface = (
            "startup_url"
            if uses_mcp_remote_transport(startup_config.transport)
            else "startup_stdio"
        )
        origin = "session"
        input_ref = _startup_server_input_ref(startup_config)
        explicit_auth = any(
            key.casefold() in {"authorization", "x-hf-authorization"}
            for key in (startup_config.headers or {})
        )
    else:
        surface = "harness_startup"
        registry = _server_registry(fast)
        registry_origin = (
            registry.get_server_origin(server_name)
            if registry is not None and server_name
            else None
        )
        origin = registry_origin if registry_origin in {"central", "card"} else "session"
        input_ref = request.config_path or server_name or "MCP configuration"
        explicit_auth = False

    from fast_agent.mcp.failures import classify_mcp_failure

    return classify_mcp_failure(
        cause,
        server_name=server_name,
        origin=origin,
        surface=surface,
        input_ref=input_ref,
        stage="initialize",
        explicit_auth=explicit_auth,
    )


async def _apply_herdr_template_role(request: AgentRunRequest) -> bool:
    """Apply worker restrictions and report whether this is a top-level terminal."""
    # Templates own their command line; hc records the worker role on the terminal.
    from fast_agent.integrations.hc_children import hc_environment, read_hc_self_info

    if hc_environment() is None:
        return True
    info = await asyncio.to_thread(read_hc_self_info)
    if info is None:
        info = await asyncio.to_thread(read_hc_self_info)
    if info is None:
        # A failed lookup cannot distinguish a coordinator from a delegated template.
        logger.warning("Cannot verify hc terminal role; disabling Herdr tools and subagents.")
        request.herdr = False
    elif info.delegated_worker:
        request.herdr_worker_parent = info.parent
    else:
        return info.parent is None
    request.subagents = False
    request.subagent_model = None
    return False


async def run_agent_request(request: AgentRunRequest) -> None:
    """Run the normalized CLI request."""
    from fast_agent.cli.runtime.hc_recovery import (
        resolve_hc_startup_recovery,
        should_check_hc_recovery,
    )
    from fast_agent.cli.runtime.program_resume import build_cli_resume_command
    from fast_agent.integrations.herdr_lifecycle import herdr_startup_hold
    from fast_agent.integrations.program_resume import (
        clear_program_resume,
        configure_program_resume,
    )

    if request.live:
        from fast_agent.ui.terminal_streams import supports_interactive_live

        if not supports_interactive_live():
            typer.echo(
                "--live requires an interactive TTY (non-dumb TERM with TTY stdin/stdout).",
                err=True,
            )
            raise SystemExit(1)

    top_level_repl = False
    if request.mode == "interactive" and request.is_repl and not request.herdr_worker_parent:
        top_level_repl = await _apply_herdr_template_role(request)

    if request.mode == "interactive" and request.is_repl and request.allow_sessions:
        configure_program_resume(lambda session_id: build_cli_resume_command(request, session_id))
    else:
        configure_program_resume(None)

    try:
        if should_check_hc_recovery(request):
            with herdr_startup_hold():
                await resolve_hc_startup_recovery(request)
        startup_model_source_override = await _select_startup_model_if_needed(request)
        request.resume_endpoint = None  # Drop startup-only connection options, including raw auth.
    except PromptExitError as exc:
        raise SystemExit(0) from exc
    except SessionCheckpointBusyError as exc:
        restore_startup_screen()
        typer.echo(str(exc), err=True)
        raise SystemExit(1) from exc
    _configure_stdio_server_console(request)
    if startup_model_source_override is _StartupAction.ACP_SETUP:
        from fast_agent.acp.server.setup import run_acp_setup

        await run_acp_setup()
        return

    serve_permissions_enabled = _serve_permissions_enabled(request)
    instruction = _request_instruction(request)
    fast = _build_fast_agent(request)
    if (status := exit_status.get()) is not None:
        settings = fast._settings
        if request.schema_model:
            block_fast_exit("python.schema")
        if settings.otel and settings.otel.enabled:
            block_fast_exit("telemetry")
        if status.policy == "auto" and (
            request.reload
            or request.watch
            or request.environment
            or settings.default_environment != "local"
            or settings._plugin_tools
            or settings._plugin_post_user_turn
            or settings._plugin_tool_call_review
        ):
            block_fast_exit("custom_configuration")
    _apply_fast_args(
        fast,
        request,
        model_source_override=startup_model_source_override,
    )
    await _apply_runtime_context_overrides(fast, request)
    registering_startup_servers = True
    try:
        await _add_cli_servers(fast, request)
        registering_startup_servers = False
        # Multi-model fanout would attach the selection to every branch.
        startup_request = request
        if top_level_repl and not request.isolated and not (request.model and "," in request.model):
            startup_request = _with_auto_connect_servers(request, fast._settings)
        await _run_initialized_agent_request(
            fast,
            startup_request,
            instruction=instruction,
            serve_permissions_enabled=serve_permissions_enabled,
        )
        clear_program_resume()
    except SystemExit as exc:
        if exc.code in (None, 0):
            clear_program_resume()
        # Already reported (the harness renders startup errors before exiting).
        await _rollback_cli_startup(fast, request)
        raise
    except BaseException as exc:
        restore_startup_screen()
        failure = _classify_cli_mcp_failure(
            fast,
            request,
            exc,
            allow_untyped_startup_registration=registering_startup_servers,
        )
        await _rollback_cli_startup(fast, request)
        if failure is not None:
            from fast_agent.mcp.failures import render_mcp_failure

            typer.echo(render_mcp_failure(failure, output_format="cli"), err=True)
            raise SystemExit(1) from exc
        raise
