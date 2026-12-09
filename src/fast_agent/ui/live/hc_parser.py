"""Parser for ``herdr-core`` (``hc``) shell commands used by the live transcript."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

type HcCommandKind = Literal["info", "spawn", "send", "wait", "read", "cleanup"]

_HC_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--name",
        "-n",
        "--lines",
        "--timeout",
        "-t",
        "--label",
        "-l",
        "--template",
        "--cwd",
        "--dir",
        "--format",
        "--since",
        "--until",
        "--children",
        "--to",
        "--model",
        "-m",
        "--output",
        "--on",
    }
)
_HEREDOC_OPENER_RE = re.compile(r"^<<[-~]?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_PURE_CD_RE = re.compile(r"^cd(?:\s|$)")


def _strip_heredoc_bodies(raw_cmd: str) -> str:
    """Strip unquoted heredoc body lines while preserving the header command line."""
    if "<<" not in raw_cmd:
        return raw_cmd
    out: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    i = 0
    n = len(raw_cmd)
    while i < n:
        ch = raw_cmd[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            out.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            out.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            out.append(ch)
            i += 1
            continue
        if (
            not in_single
            and not in_double
            and raw_cmd[i : i + 2] == "<<"
            and raw_cmd[i : i + 3] != "<<<"
        ):
            m = _HEREDOC_OPENER_RE.match(raw_cmd[i:])
            if m is not None:
                delim = m.group(2)
                nl_idx = raw_cmd.find("\n", i)
                if nl_idx == -1:
                    out.append(raw_cmd[i:])
                    break
                # Preserve the full header command line (including any trailing `; cmd`)
                out.append(raw_cmd[i : nl_idx + 1])
                pos = nl_idx + 1
                while pos < n:
                    next_nl = raw_cmd.find("\n", pos)
                    if next_nl == -1:
                        line_body = raw_cmd[pos:]
                        pos = n
                    else:
                        line_body = raw_cmd[pos:next_nl]
                        pos = next_nl + 1
                    if line_body.lstrip(" \t").rstrip("\r \t") == delim:
                        break
                i = pos
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_pipe_tail(hc_part: str) -> str:
    """Strip a trailing unquoted pipe (e.g. ``hc --skill | head -60``)."""
    in_single = False
    in_double = False
    escaped = False
    n = len(hc_part)
    for i, ch in enumerate(hc_part):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "|" and not in_single and not in_double:
            prev_ch = hc_part[i - 1] if i > 0 else ""
            next_ch = hc_part[i + 1] if i + 1 < n else ""
            if prev_ch != "|" and next_ch != "|":
                return hc_part[:i].rstrip()
    return hc_part


def _split_unquoted_double_dash(seg: str) -> tuple[str, str]:
    """Split ``hc ... -- <child cmd>`` on the first unquoted `` -- `` token."""
    in_single = False
    in_double = False
    escaped = False
    for i, ch in enumerate(seg):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if not in_single and not in_double and seg[i : i + 4] == " -- ":
            return seg[:i], seg[i + 4 :]
    return seg, ""


def _split_shell_segments(raw_cmd: str) -> list[str]:
    """Strip heredoc bodies and split a shell script on unquoted ``\n`` / ``;`` / ``&&`` / ``||``."""
    cleaned = _strip_heredoc_bodies(raw_cmd)
    segments: list[str] = []
    buf: list[str] = []
    has_non_ws = False
    in_single = False
    in_double = False
    escaped = False
    paren_depth = 0
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if escaped:
            buf.append(ch)
            has_non_ws = True
            escaped = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            if i + 1 < n and cleaned[i + 1] == "\n":
                # Shell line continuation
                i += 2
                continue
            buf.append(ch)
            has_non_ws = True
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            has_non_ws = True
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            has_non_ws = True
            i += 1
            continue
        if not in_single and ch == "$" and i + 1 < n and cleaned[i + 1] == "(":
            paren_depth += 1
            buf.append("$(")
            has_non_ws = True
            i += 2
            continue
        if not in_single and paren_depth > 0:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth -= 1
            buf.append(ch)
            has_non_ws = True
            i += 1
            continue
        if not in_single and not in_double and paren_depth == 0:
            if ch == "#" and not has_non_ws:
                nl = cleaned.find("\n", i)
                if nl == -1:
                    buf = []
                    break
                buf = []
                i = nl + 1
                continue
            if ch in (";", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                has_non_ws = False
                i += 1
                continue
            if cleaned[i : i + 2] in ("&&", "||"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                has_non_ws = False
                i += 2
                continue
        buf.append(ch)
        if not ch.isspace():
            has_non_ws = True
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


@dataclass(slots=True, frozen=True)
class ParsedHcCommand:
    """Structured representation of a `herdr-core` (`hc`) shell command."""

    kind: HcCommandKind
    subcmd: str
    targets: tuple[str, ...] = ()
    model: str | None = None


def _short_hc_model(raw_model: str) -> str:
    m = raw_model.strip().strip("'\"")
    for sep_ch in ("/", "."):
        if sep_ch in m:
            head, tail = m.split(sep_ch, 1)
            # Strip provider prefixes like `copilot.gemini-4-neon` or `anthropic/claude-...`
            # without breaking version numbers like `gpt-6.2-astra`.
            if head.isalpha() and tail:
                m = tail
                break
    return m


def _parse_single_hc_segment(seg: str) -> ParsedHcCommand | None:
    s = seg.strip()
    s = re.sub(r"^(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)+", "", s)
    if not (s == "hc" or s.startswith("hc ") or s == "herdr-core" or s.startswith("herdr-core ")):
        return None

    # Split `hc ... -- <child cmd>` on unquoted `--` before child args
    hc_part, child_part = _split_unquoted_double_dash(s)

    # Strip trailing heredoc / command substitution payload from `hc send <target> ...`
    for payload_marker in ("<<", '"$(', "'$(", "$("):
        idx = hc_part.find(payload_marker)
        if idx > 0:
            hc_part = hc_part[:idx].rstrip()

    hc_part = _strip_pipe_tail(hc_part)

    tokens = hc_part.split()
    if len(tokens) < 2:
        return ParsedHcCommand(kind="info", subcmd="hc")

    sub = tokens[1].strip("'\"")
    rest = tokens[2:]

    if sub in (
        "--skill",
        "--help",
        "-h",
        "--version",
        "-V",
        "--licenses",
        "templates",
        "template",
        "ls",
        "list",
        "ps",
        "status",
        "whoami",
        "doctor",
        "info",
        "events",
        "schema",
    ):
        return ParsedHcCommand(kind="info", subcmd=sub)

    if sub in ("get", "inspect", "peek"):
        info_targets: list[str] = []
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok.startswith("-"):
                if "=" in tok:
                    i += 1
                elif tok in _HC_VALUE_FLAGS and i + 1 < len(rest):
                    i += 2
                else:
                    i += 1
                continue
            cleaned_t = tok.strip("'\",")
            if cleaned_t and cleaned_t not in info_targets:
                info_targets.append(cleaned_t)
            i += 1
        return ParsedHcCommand(kind="info", subcmd=sub, targets=tuple(info_targets))

    if sub in ("run", "spawn", "start"):
        name_val: str | None = None
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok in ("--name", "-n") and i + 1 < len(rest):
                name_val = rest[i + 1].strip("'\"")
                i += 2
                continue
            if tok.startswith("--name="):
                name_val = tok.split("=", 1)[1].strip("'\"")
            i += 1
        model_val: str | None = None
        if child_part:
            m_match = re.search(r"(?:--model|-m)(?:=|\s+)([^\s'\"]+)", child_part)
            if m_match:
                model_val = _short_hc_model(m_match.group(1))
            if not name_val:
                n_match = re.search(r"--name(?:=|\s+)([^\s'\"]+)", child_part)
                if n_match:
                    name_val = n_match.group(1)
        targets = (name_val,) if name_val else ()
        return ParsedHcCommand(kind="spawn", subcmd=sub, targets=targets, model=model_val)

    if sub in ("send", "msg", "tell", "keys", "put"):
        target: str | None = None
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok in ("--to", "--name", "-n") and i + 1 < len(rest):
                target = rest[i + 1].strip("'\"")
                break
            if tok.startswith("--to="):
                target = tok.split("=", 1)[1].strip("'\"")
                break
            if tok.startswith("-"):
                i += 2 if tok in _HC_VALUE_FLAGS else 1
                continue
            target = tok.strip("'\"")
            break
        return ParsedHcCommand(kind="send", subcmd=sub, targets=(target,) if target else ())

    if sub in (
        "wait",
        "read",
        "screen",
        "tail",
        "logs",
        "kill",
        "stop",
        "rm",
        "remove",
        "clean",
        "interrupt",
    ):
        kind: HcCommandKind = (
            "wait"
            if sub == "wait"
            else ("read" if sub in ("read", "screen", "tail", "logs") else "cleanup")
        )
        pos_targets: list[str] = []
        children_flag = False
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok == "--children":
                children_flag = True
                if i + 1 < len(rest) and not rest[i + 1].startswith("-"):
                    i += 2
                else:
                    i += 1
                continue
            if tok.startswith("--children="):
                children_flag = True
                i += 1
                continue
            if tok in ("--all", "-a"):
                children_flag = True
                i += 1
                continue
            if tok.startswith("-"):
                if "=" in tok:
                    i += 1
                elif tok in _HC_VALUE_FLAGS and i + 1 < len(rest):
                    i += 2
                else:
                    i += 1
                continue
            cleaned_t = tok.strip("'\",")
            if cleaned_t and cleaned_t not in pos_targets:
                pos_targets.append(cleaned_t)
            i += 1
        if not pos_targets and children_flag:
            pos_targets.append("children")
        return ParsedHcCommand(kind=kind, subcmd=sub, targets=tuple(pos_targets))

    return None


def parse_hc_shell_commands(raw_cmd: str) -> list[ParsedHcCommand] | None:
    """Parse a shell command string if (and only if) every chained segment is an `hc` command."""
    if not raw_cmd or not raw_cmd.strip():
        return None
    segments = [
        seg for seg in _split_shell_segments(raw_cmd) if not _PURE_CD_RE.match(seg)
    ]
    if not segments:
        return None
    parsed: list[ParsedHcCommand] = []
    for seg in segments:
        item = _parse_single_hc_segment(seg)
        if item is None:
            return None
        parsed.append(item)
    return parsed or None


def extract_embedded_hc_commands(raw_cmd: str) -> list[ParsedHcCommand]:
    """Extract non-info `hc` commands embedded inside a mixed multi-line/chained shell script."""
    if not raw_cmd or not raw_cmd.strip():
        return []
    found: list[ParsedHcCommand] = []
    for seg in _split_shell_segments(raw_cmd):
        if _PURE_CD_RE.match(seg):
            continue
        item = _parse_single_hc_segment(seg)
        if item is not None and item.kind != "info":
            found.append(item)
    return found
