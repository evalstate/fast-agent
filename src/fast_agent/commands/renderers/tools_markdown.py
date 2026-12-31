"""Markdown renderers for tool summaries."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from fast_agent.commands.renderers.markdown_blocks import (
    markdown_heading,
    wrapped_quote_lines,
)
from fast_agent.commands.summary_utils import optional_string
from fast_agent.commands.tool_summaries import (
    TOOL_ACTIVITY_HELP,
    code_tool_description,
    format_token_estimate,
    format_tool_calls,
    provider_tool_status_label,
    ptc_settings_label,
    tool_activity_badges,
)
from fast_agent.mcp.common import get_resource_name, is_namespaced_name
from fast_agent.ptc.mentions import tool_mention_token
from fast_agent.tools.tool_surface import LARGE_STUB_TOKENS, ToolExposure
from fast_agent.utils.markdown import escape_markdown_text, markdown_code_span

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mcp_types import Tool

    from fast_agent.commands.tool_summaries import ProviderToolSummary, ToolsListing, ToolSummary
    from fast_agent.tools.tool_surface import SurfaceTool, ToolSurface

TOOLS_LIST_HINT = (
    "`/tools view <name>` inspects · `/tools select` attaches · "
    "`/tools ptc` shows what the model sees · `/tools list --all` lists signatures"
)
PTC_QUERY = "ptc"
"""``/tools ptc`` shows the code tool description exactly as the model receives it."""


def render_tool_schema_markdown(
    tool: "Tool",
    *,
    preamble: "Sequence[str]" = (),
    epilogue: "Sequence[str]" = (),
) -> str:
    name = escape_markdown_text(tool.name)
    input_schema = json.dumps(tool.input_schema, ensure_ascii=False, indent=2)
    sections = [
        f"# Tool schema: {name}",
        *preamble,
        f"## Input schema\n\n```json\n{input_schema}\n```",
    ]
    if tool.output_schema is not None:
        output_schema = json.dumps(tool.output_schema, ensure_ascii=False, indent=2)
        sections.append(
            "## Structured output schema\n\n"
            "Supplied by the MCP tool declaration.\n\n"
            f"```json\n{output_schema}\n```"
        )
    sections.extend(epilogue)
    return "\n\n".join(sections)


def _large_stub_note() -> str:
    return f"⚠ Large stub (≥ ~{LARGE_STUB_TOKENS} tokens)."


def _deferred_note(tool_name: str) -> str:
    return (
        f"Not in the {markdown_code_span(tool_name)} description; still callable. "
        f"{markdown_code_span('search_tools(query=..., server=...)')} finds them; "
        f"{markdown_code_span('/tools select <name>')} or {markdown_code_span('^tool:<name>')} "
        "attaches definitions to your message."
    )


def render_ptc_description_markdown(surface: "ToolSurface") -> str | None:
    """Render the code tool description verbatim with its schema; None when PTC is off."""
    ptc = surface.programmatic
    code_tool = surface.find(ptc.tool_name) if ptc is not None else None
    if ptc is None or code_tool is None:
        return None
    description = code_tool.tool.description or ""
    longest_run = max((len(run) for run in re.findall(r"`+", description)), default=0)
    fence = "`" * max(3, longest_run + 1)
    input_schema = json.dumps(code_tool.tool.input_schema, ensure_ascii=False, indent=2)
    sections = [
        f"# Code mode: {escape_markdown_text(ptc.tool_name)}",
        f"_{escape_markdown_text(ptc_settings_label(ptc, verbose=True))}_",
        (
            f"Sent to the model verbatim as the {markdown_code_span(ptc.tool_name)} tool "
            f"description ({format_token_estimate(code_tool.context_tokens)} with its schema)."
        ),
        f"{fence}text\n{description.rstrip()}\n{fence}",
        f"## Input schema\n\n```json\n{input_schema}\n```",
    ]
    if code_tool.tool.output_schema is not None:
        output_schema = json.dumps(code_tool.tool.output_schema, ensure_ascii=False, indent=2)
        sections.append(
            "## Structured output schema\n\n"
            "Supplied by the MCP tool declaration.\n\n"
            f"```json\n{output_schema}\n```"
        )
    return "\n\n".join(sections)


def render_tool_query_markdown(
    name: str, surface: ToolSurface, *, call_counts: Mapping[str, int] | None = None
) -> str | None:
    """Render ``/tools <name>``: one tool, or the full PTC description for ``ptc``."""
    surface_tool = surface.find(name)
    if surface_tool is None and name.casefold() == PTC_QUERY and surface.programmatic is not None:
        surface_tool = surface.find(surface.programmatic.tool_name)
    if surface_tool is None:
        # Only suggest visible tools. Display order does not determine MCP routing.
        matches = sorted(
            {
                item.tool.name
                for item in surface.tools
                if is_namespaced_name(item.tool.name) and get_resource_name(item.tool.name) == name
            }
        )
        if not matches:
            return None
        commands = [markdown_code_span(f"/tools view {match}") for match in matches]
        if len(commands) == 1:
            return f"Use the full tool name: {commands[0]}"
        return (
            f"Multiple tools match {markdown_code_span(name)}. Choose a full name:\n\n"
            + "\n".join(f"- {command}" for command in commands)
        )

    detail = render_tool_detail_markdown(surface_tool, surface)
    if call_counts is not None:
        count = call_counts.get(surface_tool.tool.name, 0)
        detail += f"\n\n{format_tool_calls(count)} in retained history."
    return detail


def render_tool_detail_markdown(surface_tool: "SurfaceTool", surface: "ToolSurface") -> str:
    """Render one tool, explaining how the model reaches it."""
    tool = surface_tool.tool
    ptc = surface.programmatic
    if ptc is not None and tool.name == ptc.tool_name:
        return render_ptc_description_markdown(surface) or render_tool_schema_markdown(tool)

    preamble: list[str] = []
    epilogue: list[str] = []
    if ptc is not None and surface_tool.exposure is ToolExposure.PROGRAMMATIC:
        python_name = surface_tool.python_name or tool.name
        callable_as = (
            f"Callable from {markdown_code_span(ptc.tool_name)} as "
            f"{markdown_code_span(f'await {python_name}(...)')}"
        )
        if surface_tool.deferred:
            note = (
                f"{callable_as}; deferred from the initial {markdown_code_span(ptc.tool_name)} "
                f"description (discoverable via {markdown_code_span('search_tools')} or "
                f"attachable with {markdown_code_span(tool_mention_token(python_name))}, "
                f"{format_token_estimate(surface_tool.stub_tokens)})."
            )
        elif surface_tool.late:
            note = (
                f"{callable_as}; added after the initial {markdown_code_span(ptc.tool_name)} "
                f"description was sent (announced in conversation context, "
                f"{format_token_estimate(surface_tool.stub_tokens)})."
            )
        else:
            note = (
                f"{callable_as}; its definition is not sent to the model as a tool. The stub "
                f"adds {format_token_estimate(surface_tool.context_tokens)} to the "
                f"{markdown_code_span(ptc.tool_name)} description."
            )
        if surface_tool.large:
            note += f" {_large_stub_note()}"
        preamble.append(f"## Python stub\n\n```python\n{surface_tool.stub or ''}\n```")
        epilogue.append(note)
        if surface_tool.changed:
            epilogue.append("Definition changed since it was shown to the model.")
        elif surface_tool.deferred or surface_tool.late:
            seen = "seen" if surface_tool.seen else "not seen"
            epilogue.append(f"Signature: {seen} in context.")
    elif ptc is not None and surface_tool.direct_reason is not None:
        epilogue.append(
            f"Sent to the model directly alongside {markdown_code_span(ptc.tool_name)} "
            f"({escape_markdown_text(surface_tool.direct_reason)})."
        )
    return render_tool_schema_markdown(tool, preamble=preamble, epilogue=epilogue)


def _format_args(args: list[str] | None) -> str | None:
    if not args:
        return None
    normalized_args = [arg for value in args if (arg := optional_string(value)) is not None]
    if not normalized_args:
        return None
    return ", ".join(markdown_code_span(arg) for arg in normalized_args)


def _format_context(summary: "ToolSummary") -> str:
    if summary.deferred:
        return f" · {format_token_estimate(summary.stub_tokens)} on demand"
    if summary.late:
        return f" · {format_token_estimate(summary.stub_tokens)} late"
    if summary.context_tokens is None:
        return ""
    context = f" · {format_token_estimate(summary.context_tokens)}"
    return f"{context} ⚠ large" if summary.large else context


def _format_header(*, index: int, summary: "ToolSummary") -> str:
    header = f"{index}. **{escape_markdown_text(summary.name)}**"
    suffix = optional_string(summary.suffix)
    title = optional_string(summary.title)

    if suffix is not None:
        header = f"{header} _{escape_markdown_text(suffix)}_"
    if title is not None:
        header = f"{header} — {escape_markdown_text(title)}"

    activity = tool_activity_badges(
        seen=summary.seen, call_count=summary.call_count, changed=summary.changed
    )
    return header + _format_context(summary) + (f" · {activity}" if activity else "")


def _format_function_header(*, index: int, summary: "ToolSummary") -> str:
    header = f"{index}. {markdown_code_span(summary.signature or summary.name)}"
    suffix = optional_string(summary.suffix)
    if suffix is not None:
        header = f"{header} _{escape_markdown_text(suffix)}_"
    activity = tool_activity_badges(
        seen=summary.seen, call_count=summary.call_count, changed=summary.changed
    )
    return header + _format_context(summary) + (f" · {activity}" if activity else "")


def _format_provider_tool(summary: "ProviderToolSummary") -> str:
    status = provider_tool_status_label(summary)
    return (
        f"- **{escape_markdown_text(summary.name)}** "
        f"_({escape_markdown_text(status)})_ — "
        f"{escape_markdown_text(summary.description)}"
    )


def _format_tool_detail(label: str, value: str) -> str:
    return f"    > **{label}:** {value}"


def _format_wrapped_description(description: str) -> list[str]:
    return wrapped_quote_lines(escape_markdown_text(description), prefix="    > ")


def _model_tool_lines(listing: "ToolsListing") -> list[str]:
    lines = [
        (
            f"## Sent to the model ({len(listing.model)} · "
            f"{format_token_estimate(listing.model_tokens)})"
        ),
        "",
    ]
    code_tool_name = listing.ptc.tool_name if listing.ptc else None
    for index, summary in enumerate(listing.model, start=1):
        lines.append(_format_header(index=index, summary=summary))

        description = (
            code_tool_description(listing)
            if summary.name == code_tool_name
            else summary.description or ""
        )
        lines.extend(_format_wrapped_description(description))

        args_line = _format_args(summary.args)
        if args_line:
            lines.append(_format_tool_detail("Args", args_line))

        template = optional_string(summary.template)
        if template is not None:
            lines.append(_format_tool_detail("Template", markdown_code_span(template)))

        if summary.direct_reason is not None:
            lines.append(_format_tool_detail("Direct", escape_markdown_text(summary.direct_reason)))

        lines.append("")
    return lines


def _function_lines(summaries: "list[ToolSummary]", *, start: int) -> list[str]:
    lines: list[str] = []
    for index, summary in enumerate(summaries, start=start):
        lines.append(_format_function_header(index=index, summary=summary))
        if summary.python_name and summary.python_name != summary.name:
            lines.append(_format_tool_detail("Tool", markdown_code_span(summary.name)))
        lines.extend(_format_wrapped_description(summary.description or ""))
        lines.append("")
    return lines


def _function_group_lines(groups: "list[tuple[str, list[ToolSummary]]]") -> list[str]:
    lines: list[str] = []
    for group, summaries in groups:
        labels: list[str] = []
        for summary in summaries:
            label = markdown_code_span(summary.python_name or summary.name)
            activity = tool_activity_badges(
                seen=summary.seen, call_count=summary.call_count, changed=summary.changed
            )
            labels.append(f"{label} ({activity})" if activity else label)
        names = ", ".join(labels)
        lines.append(f"- **{escape_markdown_text(group)}** ({len(summaries)}): {names}")
    return [*lines, ""] if lines else lines


def _deferred_tool_lines(listing: "ToolsListing", *, show_all: bool, start: int) -> list[str]:
    ptc = listing.ptc
    deferred = listing.deferred
    if ptc is None or not deferred:
        return []
    lines = [
        (
            f"## Searchable from {escape_markdown_text(ptc.tool_name)} "
            f"({len(deferred)} · {format_token_estimate(listing.deferred_tokens)} on demand)"
        ),
        "",
        _deferred_note(ptc.tool_name),
        "",
    ]
    if show_all:
        lines.extend(_function_lines(deferred, start=start))
    else:
        lines.extend(_function_group_lines(listing.deferred_groups()))
    return lines


def _programmatic_tool_lines(listing: "ToolsListing", *, show_all: bool) -> list[str]:
    ptc = listing.ptc
    if ptc is None or not listing.programmatic:
        return []
    upfront = listing.upfront
    count = f"{len(upfront)} upfront" if listing.deferred else str(len(upfront))
    lines = [
        (
            f"## Callable from {escape_markdown_text(ptc.tool_name)} "
            f"({count} · {format_token_estimate(listing.programmatic_tokens)} "
            f"inside {escape_markdown_text(ptc.tool_name)})"
        ),
        "",
    ]
    start = len(listing.model) + 1
    if show_all:
        lines.extend(_function_lines(upfront, start=start))
    else:
        lines.extend(_function_group_lines(listing.programmatic_groups()))

    large = listing.large_programmatic
    if large:
        names = ", ".join(
            f"{markdown_code_span(summary.python_name or summary.name)} "
            f"{format_token_estimate(summary.context_tokens or 0)}"
            for summary in large
        )
        warning = f"> ⚠ Large tool definitions (≥ ~{LARGE_STUB_TOKENS} tokens each) in prompt: "
        lines.extend([warning + names, ""])
    lines.extend(_deferred_tool_lines(listing, show_all=show_all, start=start + len(upfront)))
    if not show_all:
        lines.extend([f"_{TOOLS_LIST_HINT}_", ""])
    return lines


def render_tools_markdown(
    listing: "ToolsListing",
    *,
    heading: str,
    show_all: bool = False,
) -> str:
    lines = [markdown_heading(heading), ""]
    if listing.model or listing.programmatic:
        lines.extend([TOOL_ACTIVITY_HELP, ""])

    if listing.ptc is not None:
        lines.extend([f"_{escape_markdown_text(ptc_settings_label(listing.ptc))}_", ""])

    if listing.model:
        lines.extend(_model_tool_lines(listing))

    lines.extend(_programmatic_tool_lines(listing, show_all=show_all))

    if listing.provider:
        if listing.model or listing.programmatic:
            lines.append("")
        provider_heading = "## Provider-managed / hosted tools"
        if listing.ptc is not None:
            provider_heading += " (not callable from code)"
        lines.extend([provider_heading, ""])
        lines.extend(_format_provider_tool(summary) for summary in listing.provider)

    return "\n".join(lines).rstrip()
