"""History and usage markdown formatters for the live TUI."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from fast_agent.config import get_settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.types import PromptMessageExtended


def _safe_fence(text: str) -> str:
    max_ticks = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=2)
    return "`" * max(3, max_ticks + 1)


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


def _extract_history_user_text(msg: Any) -> tuple[str, list[str]]:
    content = getattr(msg, "content", None)
    if isinstance(content, list) and content:
        try:
            from fast_agent.ui.message_display_helpers import build_user_message_display

            disp, att = build_user_message_display([msg])
            clean_disp = re.sub(
                r"\s*<fastagent:tool-sources>.*?</fastagent:tool-sources>\s*",
                "",
                disp,
                flags=re.DOTALL,
            ).strip()
            if clean_disp and clean_disp != "<no text>":
                return clean_disp, list(att or ())
            return "", list(att or ())
        except Exception:
            pass
        try:
            from fast_agent.ptc.context_blocks import user_authored_text

            authored = user_authored_text(content)
            if authored is not None:
                return authored.strip(), []
        except Exception:
            pass
    all_text_fn = getattr(msg, "all_text", None)
    if callable(all_text_fn):
        return str(all_text_fn() or "").strip(), []
    last_text_fn = getattr(msg, "last_text", None)
    if callable(last_text_fn):
        return str(last_text_fn() or "").strip(), []
    if isinstance(content, str):
        return content.strip(), []
    return "", []


def _extract_history_assistant_text(msg: Any) -> str:
    content = getattr(msg, "content", None)
    if isinstance(content, list) and content:
        try:
            from fast_agent.ptc.context_blocks import user_authored_text

            authored = user_authored_text(content)
            if authored is not None:
                return authored.strip()
        except Exception:
            pass
    all_text_fn = getattr(msg, "all_text", None)
    if callable(all_text_fn):
        return str(all_text_fn() or "").strip()
    last_text_fn = getattr(msg, "last_text", None)
    if callable(last_text_fn):
        return str(last_text_fn() or "").strip()
    return ""


def _format_history_turn_markdown(
    turn: Sequence[Any],
) -> tuple[str, list[Any]]:
    import hashlib as _hashlib

    from fast_agent.constants import FAST_AGENT_PTC_CALLS, FAST_AGENT_TOOL_TIMING, REASONING
    from fast_agent.mcp.tool_result_metadata import get_tool_result_media_preview
    from fast_agent.ui.live.reducer import _parse_monty_output, extract_sandbox_code_arg
    from fast_agent.ui.terminal_images import (
        extract_image_render_items,
        read_markdown_image_source,
    )
    from fast_agent.utils.markdown import markdown_code_span

    if not turn:
        return "(empty turn)", []

    seen_digests: set[str] = set()
    artifacts: list[Any] = []

    def _collect_blocks_images(blocks: Any) -> None:
        if not isinstance(blocks, (list, tuple)) or not blocks:
            return
        with suppress(Exception):
            for item in extract_image_render_items(blocks):
                art = item.artifact
                digest = _hashlib.sha256(art.data).hexdigest()
                if digest not in seen_digests:
                    seen_digests.add(digest)
                    artifacts.append(art)

    def _collect_markdown_images(md_text: str) -> None:
        if "![" not in md_text:
            return
        cfg = get_settings()
        for m in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", md_text):
            target = m.group(2).strip()
            with suppress(Exception):
                art = read_markdown_image_source(target, config=cfg)
                if art is not None:
                    digest = _hashlib.sha256(art.data).hexdigest()
                    if digest not in seen_digests:
                        seen_digests.add(digest)
                        artifacts.append(art)

    results_by_id: dict[str, Any] = {}
    timings_by_id: dict[str, float] = {}
    for msg in turn:
        if getattr(msg, "role", None) != "user":
            continue
        t_res = getattr(msg, "tool_results", None)
        if isinstance(t_res, dict) and t_res:
            for tid, res in t_res.items():
                results_by_id[str(tid)] = res
                _collect_blocks_images(
                    get_tool_result_media_preview(res) or getattr(res, "content", None)
                )
        channels = getattr(msg, "channels", None)
        if isinstance(channels, dict):
            for block in channels.get(FAST_AGENT_TOOL_TIMING) or ():
                raw_txt = getattr(block, "text", None)
                if isinstance(raw_txt, str) and raw_txt:
                    with suppress(Exception):
                        pdata = json.loads(raw_txt)
                        if isinstance(pdata, dict):
                            for cid, entry in pdata.items():
                                if isinstance(entry, dict) and isinstance(
                                    entry.get("timing_ms"), (int, float)
                                ):
                                    timings_by_id[str(cid)] = float(entry["timing_ms"])

    sections: list[str] = []
    step_no = 0
    has_steps = any(bool(getattr(m, "tool_calls", None)) for m in turn)

    for msg in turn:
        role = getattr(msg, "role", None)
        if role == "user":
            t_res = getattr(msg, "tool_results", None)
            if isinstance(t_res, dict) and t_res:
                continue
            _collect_blocks_images(getattr(msg, "content", None))
            u_text, attachments = _extract_history_user_text(msg)
            att_suffix = (
                f" *(attachments: {', '.join(markdown_code_span(a) for a in attachments)})*"
                if attachments
                else ""
            )
            if u_text:
                quoted = "\n".join(f"> {ln}" if ln else ">" for ln in u_text.splitlines())
                sections.append(f"**Prompt**{att_suffix}\n{quoted}")
            elif att_suffix:
                sections.append(f"**Prompt**{att_suffix}")
            continue

        if role != "assistant":
            continue

        _collect_blocks_images(getattr(msg, "content", None))
        channels = getattr(msg, "channels", None)
        if isinstance(channels, dict) and REASONING in channels:
            r_parts = [
                str(getattr(b, "text", ""))
                for b in (channels.get(REASONING) or ())
                if getattr(b, "text", None)
            ]
            r_text = "\n".join(r_parts).strip()
            if r_text:
                r_short = _truncate_lines_and_chars(r_text, max_lines=3, max_chars=240)
                r_flat = " ".join(r_short.split())
                sections.append(f"*Reasoning:* {r_flat}")

        a_text = _extract_history_assistant_text(msg)
        tool_calls = getattr(msg, "tool_calls", None)
        has_calls = isinstance(tool_calls, dict) and bool(tool_calls)

        if a_text and has_calls:
            _collect_markdown_images(a_text)
            sections.append(a_text)

        if has_calls and isinstance(tool_calls, dict):
            for tid, call in tool_calls.items():
                step_no += 1
                tid_str = str(tid)
                params = getattr(call, "params", call)
                tname = str(getattr(params, "name", "") or tid_str)
                targs = getattr(params, "arguments", None)
                args_dict = targs if isinstance(targs, dict) else {}
                res = results_by_id.get(tid_str)
                raw_is_err = getattr(res, "is_error", None)
                is_err = bool(
                    raw_is_err if raw_is_err is not None else getattr(res, "isError", False)
                )
                dur_ms = timings_by_id.get(tid_str)

                res_text = ""
                if res is not None:
                    res_content = getattr(res, "content", None)
                    if isinstance(res_content, list):
                        res_text = "\n".join(
                            str(getattr(b, "text", ""))
                            for b in res_content
                            if getattr(b, "text", None)
                        )
                    elif isinstance(res, str):
                        res_text = res

                if tname == "exec_sandbox":
                    code = extract_sandbox_code_arg(args_dict).strip()
                    parsed_m = _parse_monty_output(res_text, is_error=is_err)
                    failed = is_err or bool(parsed_m["header_failed"])
                    if dur_ms is None and parsed_m["header_duration_s"] is not None:
                        dur_ms = float(parsed_m["header_duration_s"]) * 1000.0
                    res_meta = (
                        (getattr(res, "meta", None) or getattr(res, "_meta", None))
                        if res is not None
                        else None
                    )
                    ptc_calls = (
                        res_meta.get(FAST_AGENT_PTC_CALLS) if isinstance(res_meta, dict) else None
                    )
                    ptc_list = ptc_calls if isinstance(ptc_calls, list) else []
                    status_badge = "✗ failed" if failed else "✓ ok"
                    dur_str = _fmt_ms_compact(dur_ms)
                    calls_badge = (
                        f" · {len(ptc_list)} call{'s' if len(ptc_list) != 1 else ''}"
                        if ptc_list
                        else ""
                    )
                    step_lines = [
                        f"**Step {step_no} · `python (sandbox)`** — {status_badge}"
                        + (f" ({dur_str})" if dur_str != "—" else "")
                        + calls_badge
                    ]
                    if code:
                        code_preview = _truncate_lines_and_chars(code, max_lines=24, max_chars=1800)
                        f_py = _safe_fence(code_preview)
                        step_lines.append(f"{f_py}python\n{code_preview}\n{f_py}")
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
                                f" ({_fmt_ms_compact(float(p_dur))})"
                                if isinstance(p_dur, (int, float))
                                else ""
                            )
                            step_lines.append(f"- {'✗' if p_err else '✓'} `{disp_pt}`{p_dur_s}")
                    out_body = (
                        str(parsed_m["error_headline"] or "")
                        if failed and parsed_m["error_headline"]
                        else str(parsed_m["stdout_text"] or "")
                    )
                    out_preview = _truncate_lines_and_chars(out_body, max_lines=6, max_chars=480)
                    if out_preview:
                        f_txt = _safe_fence(out_preview)
                        step_lines.append(f"{f_txt}text\n{out_preview}\n{f_txt}")
                    sections.append("\n".join(step_lines))
                else:
                    disp_name = tname.replace("__", ".")
                    status_badge = "✗ failed" if is_err else "✓ ok"
                    dur_str = _fmt_ms_compact(dur_ms)
                    step_lines = [
                        f"**Step {step_no} · {markdown_code_span(disp_name)}** — {status_badge}"
                        + (f" ({dur_str})" if dur_str != "—" else "")
                    ]
                    cmd_arg = args_dict.get("command")
                    if isinstance(cmd_arg, str) and cmd_arg.strip():
                        cmd_prev = _truncate_lines_and_chars(cmd_arg, max_lines=8, max_chars=500)
                        f_sh = _safe_fence(cmd_prev)
                        step_lines.append(f"{f_sh}bash\n{cmd_prev}\n{f_sh}")
                    elif args_dict:
                        compact_args = ", ".join(
                            f"{k}={repr(v)[:60]}" for k, v in list(args_dict.items())[:4]
                        )
                        step_lines.append(f"Args: {markdown_code_span(compact_args)}")
                    out_preview = _truncate_lines_and_chars(res_text, max_lines=6, max_chars=480)
                    if out_preview:
                        f_txt = _safe_fence(out_preview)
                        step_lines.append(f"{f_txt}text\n{out_preview}\n{f_txt}")
                    sections.append("\n".join(step_lines))

        if a_text and not has_calls:
            _collect_markdown_images(a_text)
            if has_steps:
                sections.append(f"**Response**\n\n{a_text}")
            else:
                sections.append(a_text)

    if not sections:
        return "(empty turn)", artifacts
    return "\n\n".join(sections), artifacts


def _format_history_overview_markdown(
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


def _format_usage_report_markdown(agents: dict[str, object]) -> str:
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
