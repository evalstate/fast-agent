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
    }
)
_HC_CHAIN_SPLIT_RE = re.compile(r"\s*(?:&&|;)\s*")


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

    # Split `hc ... -- <child cmd>` before child args
    if " -- " in s:
        hc_part, child_part = s.split(" -- ", 1)
    else:
        hc_part, child_part = s, ""

    # Strip trailing heredoc / command substitution payload from `hc send <target> ...`
    for payload_marker in ("<<", '"$(', "'$(", "$("):
        idx = hc_part.find(payload_marker)
        if idx > 0:
            hc_part = hc_part[:idx].rstrip()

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
        "templates",
        "template",
        "ls",
        "list",
        "ps",
        "status",
        "whoami",
        "doctor",
        "info",
    ):
        return ParsedHcCommand(kind="info", subcmd=sub)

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

    if sub in ("send", "msg", "tell"):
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

    if sub in ("wait", "read", "screen", "tail", "logs", "kill", "stop", "rm", "remove", "clean"):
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
    if not raw_cmd:
        return None
    first_line = raw_cmd.strip().splitlines()[0].strip()
    if not first_line:
        return None
    first_line = re.sub(r"^cd\s+\S+\s*&&\s*", "", first_line)

    # Do not split `&&` / `;` inside `hc run ... -- <child>` or `hc send ... "$(cat ...)"`
    if " -- " in first_line or "<<" in first_line or "$(" in first_line:
        single = _parse_single_hc_segment(first_line)
        return [single] if single is not None else None

    segments = [seg for seg in _HC_CHAIN_SPLIT_RE.split(first_line) if seg.strip()]
    if not segments:
        return None
    parsed: list[ParsedHcCommand] = []
    for seg in segments:
        item = _parse_single_hc_segment(seg)
        if item is None:
            return None
        parsed.append(item)
    return parsed or None
