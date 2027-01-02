"""History and usage markdown formatters for the live TUI."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from fast_agent.config import get_settings
from fast_agent.ui.sandbox_display import is_sandbox_call, sandbox_display
from fast_agent.utils.markdown import markdown_code_block, markdown_code_span

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.commands.history_summaries import HistoryToolStep
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.terminal_images import ImageArtifact


def _fmt_ms_compact(ms: float | None) -> str:
    if ms is None or ms <= 0:
        return "—"
    if ms < 1000.0:
        return f"{int(round(ms))}ms"
    secs = ms / 1000.0
    if secs < 60.0:
        return f"{secs:.1f}s"
    mins = int(secs // 60)
    return f"{mins}m{secs - mins * 60:.0f}s"


def _truncate_lines_and_chars(text: str, *, max_lines: int = 8, max_chars: int = 600) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    raw_lines = cleaned.splitlines()
    truncated_lines = len(raw_lines) > max_lines
    kept = raw_lines[:max_lines]
    joined = "\n".join(kept)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    elif truncated_lines:
        joined += f"\n… (+{len(raw_lines) - max_lines} more lines)"
    return joined


def _render_tool_step(step: HistoryToolStep, step_no: int) -> str:
    from fast_agent.constants import FAST_AGENT_PTC_CALLS
    from fast_agent.ui.live.reducer import _parse_monty_output

    args_dict = step.call.arguments or {}
    res = step.result
    is_err = step.status == "failed"
    status = {"pending": "pending", "failed": "✗ failed", "completed": "✓ ok"}[step.status]
    dur_ms = step.timing_ms
    res_text = "\n".join(block.text for block in res.content if block.type == "text") if res else ""

    if is_sandbox_call(step.call.tool_name, step.metadata):
        display = sandbox_display(args_dict, step.metadata)
        code = display.code.strip()
        parsed_m = _parse_monty_output(res_text, is_error=is_err)
        failed = is_err or bool(parsed_m["header_failed"])
        if dur_ms is None and parsed_m["header_duration_s"] is not None:
            dur_ms = float(parsed_m["header_duration_s"]) * 1000.0
        ptc_calls = (res.meta or {}).get(FAST_AGENT_PTC_CALLS) if res else None
        ptc_list = ptc_calls if isinstance(ptc_calls, list) else []
        if failed:
            status = "✗ failed"
        dur_str = _fmt_ms_compact(dur_ms)
        calls_badge = (
            f" · {len(ptc_list)} call{'s' if len(ptc_list) != 1 else ''}" if ptc_list else ""
        )
        step_lines = [
            f"**Step {step_no} · `python (sandbox)`** — {status}"
            + (f" ({dur_str})" if dur_str != "—" else "")
            + calls_badge
        ]
        if code:
            code_preview = _truncate_lines_and_chars(code, max_lines=24, max_chars=1800)
            step_lines.append(markdown_code_block(code_preview, language="python"))
        step_lines.extend(f"- {markdown_code_span(row)}" for row in display.rows)
        if ptc_list:
            for p_rec in ptc_list:
                if not isinstance(p_rec, dict):
                    continue
                raw_pt = str(p_rec.get("tool") or p_rec.get("function") or "tool")
                disp_pt = raw_pt.replace("__", ".")
                p_err = bool(p_rec.get("is_error"))
                p_dur = p_rec.get("timing_ms")
                if p_dur is None:
                    p_dur = p_rec.get("duration_ms")
                p_dur_s = (
                    f" ({_fmt_ms_compact(float(p_dur))})" if isinstance(p_dur, (int, float)) else ""
                )
                step_lines.append(f"- {'✗' if p_err else '✓'} `{disp_pt}`{p_dur_s}")
        out_body = (
            str(parsed_m["error_headline"] or "")
            if failed and parsed_m["error_headline"]
            else str(parsed_m["stdout_text"] or "")
        )
        out_preview = _truncate_lines_and_chars(out_body, max_lines=6, max_chars=480)
        if out_preview:
            step_lines.append(markdown_code_block(out_preview, language="text"))
        return "\n".join(step_lines)

    display_name = step.call.tool_name.replace("__", ".")
    duration = f" ({_fmt_ms_compact(dur_ms)})" if dur_ms else ""
    lines = [f"**Step {step_no} · {markdown_code_span(display_name)}** — {status}{duration}"]
    metadata = step.metadata or {}
    code_arg = metadata.get("code_arg") if metadata.get("variant") == "code" else "command"
    code = args_dict.get(code_arg) if isinstance(code_arg, str) else None
    if isinstance(code, str) and code.strip():
        language = metadata.get("language", "bash")
        language = (
            language if isinstance(language, str) and re.fullmatch(r"[\w+.-]+", language) else ""
        )
        lines.append(markdown_code_block(code, language=language))
    elif args_dict:
        args = ", ".join(f"{k}={v!r}" for k, v in args_dict.items())
        lines.append(f"Args: {markdown_code_span(args)}")
    if res_text:
        lines.append(markdown_code_block(res_text, language="text"))
    if res is not None and res.structured_content is not None:
        structured = json.dumps(res.structured_content, indent=2, ensure_ascii=False)
        if structured != res_text:
            lines.extend(
                ["**Structured content**", markdown_code_block(structured, language="json")]
            )
    return "\n".join(lines)


def format_history_turn_markdown(
    turn: Sequence[PromptMessageExtended],
) -> tuple[str, list[ImageArtifact]]:
    from fast_agent.commands.history_summaries import history_message_text, history_tool_steps
    from fast_agent.constants import REASONING
    from fast_agent.mcp.tool_result_metadata import get_tool_result_media_preview
    from fast_agent.ui.message_display_helpers import extract_user_attachments
    from fast_agent.ui.terminal_images import (
        extract_image_render_items,
        read_markdown_image_source,
    )

    if not turn:
        return "(empty turn)", []

    artifacts: list[ImageArtifact] = []

    def _collect_blocks_images(blocks: Any) -> None:
        if not isinstance(blocks, (list, tuple)) or not blocks:
            return
        with suppress(Exception):
            artifacts.extend(item.artifact for item in extract_image_render_items(blocks))

    def _collect_markdown_images(md_text: str) -> None:
        if "![" not in md_text:
            return
        cfg = get_settings()
        for m in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", md_text):
            target = m.group(2).strip()
            with suppress(Exception):
                art = read_markdown_image_source(target, config=cfg)
                if art is not None:
                    artifacts.append(art)

    sections: list[str] = []
    step_no = 0
    for msg, steps in zip(turn, history_tool_steps(turn), strict=True):
        for step in steps:
            if step.result is not None:
                _collect_blocks_images(
                    get_tool_result_media_preview(step.result) or step.result.content
                )
        _collect_blocks_images(msg.content)
        text = history_message_text(msg).strip()
        if msg.role == "user":
            if msg.tool_results:
                continue
            attachments = extract_user_attachments(msg)
            att_suffix = (
                f" *(attachments: {', '.join(markdown_code_span(a) for a in attachments)})*"
                if attachments
                else ""
            )
            if text:
                quoted = "\n".join(f"> {ln}" if ln else ">" for ln in text.splitlines())
                sections.append(f"**Prompt**{att_suffix}\n{quoted}")
            elif att_suffix:
                sections.append(f"**Prompt**{att_suffix}")
            continue

        if msg.role != "assistant":
            continue

        reasoning = (msg.channels or {}).get(REASONING, ())
        if reasoning:
            raw = "\n".join(block.text for block in reasoning if block.type == "text").strip()
            if raw:
                preview = _truncate_lines_and_chars(raw, max_lines=3, max_chars=240)
                sections.append(f"*Reasoning:* {' '.join(preview.split())}")

        for step in steps:
            if step.call.is_remote:
                step_no += 1
                sections.append(_render_tool_step(step, step_no))
        if text:
            _collect_markdown_images(text)
            sections.append(f"**Response**\n\n{text}" if step_no and not msg.tool_calls else text)
        for step in steps:
            if not step.call.is_remote:
                step_no += 1
                sections.append(_render_tool_step(step, step_no))

    if not sections:
        return "(empty turn)", artifacts
    return "\n\n".join(sections), artifacts


def format_history_overview_markdown(
    agent_name: str,
    history: list[PromptMessageExtended],
    usage: UsageAccumulator | None = None,
) -> str:
    from fast_agent.commands.history_summaries import build_history_turn_report
    from fast_agent.constants import FAST_AGENT_PTC_CALLS
    from fast_agent.types.conversation_summary import ConversationSummary
    from fast_agent.utils.markdown import escape_markdown_table_cell
    from fast_agent.utils.timing_display import format_duration_ms, format_rate_per_second

    if not history:
        return f"Agent `{agent_name}` has no messages in history yet."

    report = build_history_turn_report(history)
    conv = ConversationSummary(messages=history)

    ptc_inner_calls = 0
    ptc_inner_errors = 0
    for msg in history:
        t_res = getattr(msg, "tool_results", None)
        if not isinstance(t_res, dict):
            continue
        for res in t_res.values():
            meta = getattr(res, "meta", None) or getattr(res, "_meta", None)
            if isinstance(meta, dict):
                p_calls = meta.get(FAST_AGENT_PTC_CALLS)
                if isinstance(p_calls, list):
                    for rec in p_calls:
                        if isinstance(rec, dict):
                            ptc_inner_calls += 1
                            if rec.get("is_error"):
                                ptc_inner_errors += 1

    total_tools = report.total_tool_calls
    total_errs = report.total_tool_errors
    tool_detail = f"**{total_tools}** tool step{'s' if total_tools != 1 else ''}"
    if ptc_inner_calls:
        tool_detail += f" ({ptc_inner_calls} sandbox call{'s' if ptc_inner_calls != 1 else ''})"
    if total_errs or ptc_inner_errors:
        err_sum = max(total_errs, ptc_inner_errors)
        tool_detail += f", {err_sum} error{'s' if err_sum != 1 else ''}"

    lines: list[str] = [
        (
            f"**{report.turn_count} turn{'s' if report.turn_count != 1 else ''}** · "
            f"{conv.message_count} messages "
            f"({conv.user_message_count} user, {conv.assistant_message_count} assistant) · "
            f"{tool_detail}"
        )
    ]

    if usage is not None:
        inp = int(getattr(usage, "cumulative_input_tokens", 0) or 0)
        out = int(getattr(usage, "cumulative_output_tokens", 0) or 0)
        cached = int(getattr(usage, "cumulative_cache_read_tokens", 0) or 0)
        ctx_pct = getattr(usage, "context_usage_percentage", None)
        total_tok = inp + out
        if total_tok > 0:
            tok_parts = [f"in `{inp:,}`"]
            if cached > 0:
                tok_parts.append(f"cached `{cached:,}`")
            tok_parts.append(f"out `{out:,}`")
            if isinstance(ctx_pct, (int, float)):
                tok_parts.append(f"ctx `{ctx_pct:.1f}%`")
            lines.append(f"Tokens: **{total_tok:,}** ({', '.join(tok_parts)})")

    if report.total_turn_time_ms > 0 or report.total_llm_time_ms > 0:
        t_parts: list[str] = []
        if report.total_turn_time_ms > 0:
            t_parts.append(f"turn `{format_duration_ms(report.total_turn_time_ms)}`")
        if report.total_llm_time_ms > 0:
            t_parts.append(f"llm `{format_duration_ms(report.total_llm_time_ms)}`")
        if report.total_tool_time_ms > 0:
            t_parts.append(f"tools `{format_duration_ms(report.total_tool_time_ms)}`")
        if report.average_ttft_ms is not None and report.average_ttft_ms > 0:
            t_parts.append(f"avg ttft `{format_duration_ms(report.average_ttft_ms)}`")
        if report.average_tps is not None and report.average_tps > 0:
            t_parts.append(f"`{format_rate_per_second(report.average_tps)} tok/s`")
        if t_parts:
            lines.append("Timing: " + " · ".join(t_parts))

    if report.turns:
        lines.extend(
            [
                "",
                "| # | User | Assistant | Steps | Time |",
                "| ---: | --- | --- | ---: | ---: |",
            ]
        )
        for t in report.turns:
            u_cell = escape_markdown_table_cell(t.user_snippet or "—")
            a_cell = escape_markdown_table_cell(t.assistant_snippet or "—")
            steps_cell = (
                f"{t.tool_calls} ({t.tool_errors}✗)" if t.tool_errors else str(t.tool_calls)
            )
            lines.append(
                f"| {t.turn_index} | {u_cell} | {a_cell} | {steps_cell} | "
                f"{format_duration_ms(t.turn_time_ms)} |"
            )
        lines.extend(
            [
                "",
                "Use `/history review <turn>` to inspect steps & code, or `/history rewind <turn>` to roll back.",
            ]
        )

    return "\n".join(lines)


def format_usage_report_markdown(agents: dict[str, object]) -> str:
    if not agents:
        return "No agents loaded."

    rows: list[str] = []
    for name, agent in agents.items():
        usage = getattr(agent, "usage_accumulator", None)
        llm = getattr(agent, "llm", None)
        model = (
            getattr(usage, "model", None)
            or getattr(llm, "model_name", None)
            or getattr(agent, "model", None)
            or "—"
        )
        if usage is None:
            rows.append(f"| `{name}` | `{model}` | 0 | 0 | 0 | 0 | — |")
            continue
        inp = int(getattr(usage, "cumulative_input_tokens", 0) or 0)
        cached = int(getattr(usage, "cumulative_cache_read_tokens", 0) or 0)
        out = int(getattr(usage, "cumulative_output_tokens", 0) or 0)
        turns = int(getattr(usage, "turn_count", 0) or 0)
        ctx_pct = getattr(usage, "context_usage_percentage", None)
        ctx_str = f"{ctx_pct:.1f}%" if isinstance(ctx_pct, (int, float)) else "—"
        rows.append(
            f"| `{name}` | `{model}` | {turns} | {inp:,} | {cached:,} | {out:,} | {ctx_str} |"
        )

    return "\n".join(
        [
            "| Agent | Model | Turns | Input | Cached | Output | Context |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            *rows,
        ]
    )
