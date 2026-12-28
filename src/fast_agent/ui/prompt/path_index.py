"""Toolkit-neutral workspace path index with fuzzy segment matching and narrow elision.

No Textual or ``ui.live`` imports — safe for use by ``CompletionAdapter``, ``FindFileSheet``,
and any future prompt or TUI frontend.
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import stat
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len

if TYPE_CHECKING:
    from collections.abc import Sequence

MAX_INDEX_FILES = 25_000
GIT_TIMEOUT_SECONDS = 1.0
_MAX_MENTIONED_HISTORY = 64

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".eggs",
    }
)


@dataclass(frozen=True, slots=True)
class PathEntry:
    """One indexed file or directory relative to the workspace root."""

    rel_path: str
    is_dir: bool = False
    git_status: Literal["", "M", "A", "?"] = ""
    size_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class PathMatch:
    """Ranked search match with character spans in ``entry.rel_path``."""

    entry: PathEntry
    score: float
    spans: tuple[tuple[int, int], ...] = ()
    touched_by_agent: bool = False
    recent_rank: int | None = None


def format_file_size(size_bytes: int | None) -> str:
    """Format a byte size into a compact human-readable label (e.g. ``41 KB``)."""
    if size_bytes is None or size_bytes < 0:
        return ""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    kb = size_bytes / 1024.0
    if kb < 10.0:
        return f"{kb:.1f} KB"
    if kb < 1024.0:
        return f"{kb:.0f} KB"
    mb = kb / 1024.0
    if mb < 10.0:
        return f"{mb:.1f} MB"
    return f"{mb:.0f} MB"


def _right_truncate_cells(text: str, max_cells: int, ellipsis: str = "…") -> str:
    if max_cells <= 0:
        return ""
    if cell_len(text) <= max_cells:
        return text
    ell_w = cell_len(ellipsis)
    if max_cells <= ell_w:
        return ellipsis[:max_cells]
    budget = max_cells - ell_w
    out: list[str] = []
    used = 0
    for ch in text:
        w = cell_len(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "".join(out) + ellipsis


def _take_prefix_cells(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    out: list[str] = []
    used = 0
    for ch in text:
        w = cell_len(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "".join(out)


def _take_suffix_cells(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    out: list[str] = []
    used = 0
    for ch in reversed(text):
        w = cell_len(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    out.reverse()
    return "".join(out)


def _middle_elide_basename(basename: str, budget: int) -> str:
    if budget <= 0:
        return ""
    if cell_len(basename) <= budget:
        return basename
    if budget <= 1:
        return "…"[:budget]
    if budget < 6:
        return _right_truncate_cells(basename, budget)

    avail = budget - 1  # reserve 1 cell for middle "…"
    ext = ""
    if not basename.endswith("/") and "." in basename and not basename.startswith("."):
        dot = basename.rfind(".")
        if dot > 0:
            ext = basename[dot:]

    ext_w = cell_len(ext)
    if ext and ext_w + 2 <= avail:
        right_budget = min(avail - 1, max(ext_w + 2, (avail * 3) // 5))
    else:
        right_budget = max(1, (avail + 1) // 2)
    left_budget = max(1, avail - right_budget)
    left = _take_prefix_cells(basename, left_budget)
    right = _take_suffix_cells(basename, right_budget)
    if not left:
        return _right_truncate_cells(basename, budget)
    return f"{left}…{right}"


def elide_path_segments(
    rel_path: str,
    max_cells: int,
    *,
    matched_spans: Sequence[tuple[int, int]] = (),
) -> str:
    """Elide leading directory segments to fit ``max_cells`` while preserving the basename.

    When ``cell_len(rel_path) <= max_cells``, returns ``rel_path`` unchanged.
    Otherwise drops leading directory segments with an ``…/`` prefix, keeping as many
    trailing (and matched) segments as fit. For nested paths, never drops the leading
    ``…/`` marker; if ``…/`` + basename exceeds ``max_cells``, middle-elides the basename
    preserving its extension when ``max_cells >= 8``.
    """
    _ = matched_spans  # Preserving maximum trailing segments keeps basename & trailing matches intact.
    if max_cells <= 0:
        return ""
    if cell_len(rel_path) <= max_cells:
        return rel_path

    trailing = "/" if rel_path.endswith("/") else ""
    body = rel_path[:-1] if trailing else rel_path
    parts = [p for p in body.split("/") if p != ""]
    if len(parts) <= 1:
        return _right_truncate_cells(rel_path, max_cells)

    for drop in range(1, len(parts)):
        candidate = f"…/{'/'.join(parts[drop:])}{trailing}"
        if cell_len(candidate) <= max_cells:
            return candidate

    prefix = "…/"
    prefix_w = cell_len(prefix)
    if max_cells <= prefix_w:
        return _right_truncate_cells(prefix, max_cells)

    basename = f"{parts[-1]}{trailing}"
    base_budget = max_cells - prefix_w
    if max_cells >= 8:
        elided_base = _middle_elide_basename(basename, base_budget)
    else:
        elided_base = _right_truncate_cells(basename, base_budget)
    return f"{prefix}{elided_base}"


@dataclass(frozen=True, slots=True)
class _IgnoreRule:
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool
    has_slash: bool


def _parse_gitignore(path: Path) -> list[_IgnoreRule]:
    rules: list[_IgnoreRule] = []
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return rules
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        negated = s.startswith("!")
        if negated:
            s = s[1:]
        if not s:
            continue
        dir_only = s.endswith("/")
        if dir_only:
            s = s[:-1]
        anchored = s.startswith("/")
        if anchored:
            s = s[1:]
        if not s:
            continue
        rules.append(
            _IgnoreRule(
                pattern=s,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
                has_slash="/" in s,
            )
        )
    return rules


def _matches_gitignore(
    rel_posix: str, name: str, is_dir: bool, rules: Sequence[_IgnoreRule]
) -> bool:
    ignored = False
    for rule in rules:
        if rule.dir_only and not is_dir:
            continue
        if rule.anchored or rule.has_slash:
            matched = fnmatch.fnmatch(rel_posix, rule.pattern) or fnmatch.fnmatch(
                rel_posix, f"{rule.pattern}/*"
            )
        else:
            matched = fnmatch.fnmatch(name, rule.pattern) or fnmatch.fnmatch(
                rel_posix, f"*/{rule.pattern}"
            )
        if matched:
            ignored = not rule.negated
    return ignored


def _casefold_with_map(text: str) -> tuple[str, list[int] | None]:
    """Return ``(folded, fold_to_orig)`` where ``fold_to_orig`` is ``None`` when 1-to-1."""
    folded = text.casefold()
    if len(folded) == len(text):
        return (folded, None)
    parts: list[str] = []
    fold_to_orig: list[int] = []
    for orig_idx, ch in enumerate(text):
        cf = ch.casefold()
        parts.append(cf)
        for _ in cf:
            fold_to_orig.append(orig_idx)
    return ("".join(parts), fold_to_orig)


def _map_idx(folded_idx: int, fold_to_orig: list[int] | None) -> int:
    return folded_idx if fold_to_orig is None else fold_to_orig[folded_idx]


def _merge_spans(indices: Sequence[int]) -> tuple[tuple[int, int], ...]:
    if not indices:
        return ()
    spans: list[tuple[int, int]] = []
    start = indices[0]
    prev = start
    for idx in indices[1:]:
        if idx == prev:
            continue
        if idx == prev + 1:
            prev = idx
        else:
            spans.append((start, prev + 1))
            start = idx
            prev = idx
    spans.append((start, prev + 1))
    return tuple(spans)


def _is_word_boundary(segment: str, orig_idx: int) -> bool:
    if orig_idx <= 0:
        return True
    if orig_idx >= len(segment):
        return False
    prev = segment[orig_idx - 1]
    curr = segment[orig_idx]
    if prev in ("_", "-", ".", " "):
        return True
    if prev.islower() and curr.isupper():
        return True
    return False


def _match_segment(
    q_seg: str,
    seg_orig: str,
    seg_lower: str,
    seg_offset: int,
    *,
    is_basename: bool,
    fold_to_orig: list[int] | None = None,
) -> tuple[float, list[int]] | None:
    """Match a single casefolded query segment inside one path segment."""
    if not q_seg:
        return (0.0, [])
    if len(q_seg) > len(seg_lower):
        return None

    # Fast exact / prefix / stem checks
    if seg_lower == q_seg:
        base = 30.0 if is_basename else 22.0
        return (base + len(q_seg) * 3.0, [seg_offset + i for i in range(len(seg_orig))])

    if is_basename:
        stem_lower = seg_lower.rsplit(".", 1)[0] if "." in seg_lower else seg_lower
        if stem_lower == q_seg:
            stem_orig = seg_orig.rsplit(".", 1)[0] if "." in seg_orig else seg_orig
            return (28.0 + len(q_seg) * 3.0, [seg_offset + i for i in range(len(stem_orig))])

    if seg_lower.startswith(q_seg):
        base = 20.0 if is_basename else 14.0
        return (
            base + len(q_seg) * 3.0,
            [seg_offset + _map_idx(i, fold_to_orig) for i in range(len(q_seg))],
        )

    # Contiguous substring match (preferring word boundary)
    sub_idx = seg_lower.find(q_seg)
    if sub_idx != -1:
        # Check if there is a word-boundary occurrence
        search_from = sub_idx
        best_sub = sub_idx
        while search_from != -1:
            if _is_word_boundary(seg_orig, _map_idx(search_from, fold_to_orig)):
                best_sub = search_from
                break
            search_from = seg_lower.find(q_seg, search_from + 1)
        wb_bonus = 6.0 if _is_word_boundary(seg_orig, _map_idx(best_sub, fold_to_orig)) else 0.0
        base = 12.0 if is_basename else 7.0
        return (
            base + wb_bonus + len(q_seg) * 2.5 - best_sub * 0.2,
            [seg_offset + _map_idx(best_sub + i, fold_to_orig) for i in range(len(q_seg))],
        )

    # Ordered subsequence match within the segment, favoring word boundaries & contiguity
    matched: list[int] = []
    pos = 0
    score = 8.0 if is_basename else 4.0
    prev_idx = -2
    for ch in q_seg:
        found = seg_lower.find(ch, pos)
        if found == -1:
            return None
        # Prefer a word-boundary match if one exists and still leaves room for the rest
        alt = found
        if not _is_word_boundary(seg_orig, _map_idx(found, fold_to_orig)) and found != prev_idx + 1:
            probe = seg_lower.find(ch, found + 1)
            while probe != -1:
                if _is_word_boundary(seg_orig, _map_idx(probe, fold_to_orig)):
                    alt = probe
                    break
                probe = seg_lower.find(ch, probe + 1)
            # Verify remainder can still match after alt
            if alt != found:
                rem_pos = alt + 1
                rem_ok = True
                rem_idx = len(matched) + 1
                for rch in q_seg[rem_idx:]:
                    nxt = seg_lower.find(rch, rem_pos)
                    if nxt == -1:
                        rem_ok = False
                        break
                    rem_pos = nxt + 1
                if rem_ok:
                    found = alt

        orig_found = _map_idx(found, fold_to_orig)
        if found == prev_idx + 1:
            score += 3.0
        else:
            if prev_idx >= 0:
                score -= min(4.0, (found - prev_idx - 1) * 0.5)
            if _is_word_boundary(seg_orig, orig_found):
                score += 4.0
        matched.append(seg_offset + orig_found)
        prev_idx = found
        pos = found + 1

    return (score, matched)


def _match_subsequence_full(
    q_flat: str,
    rel_orig: str,
    rel_lower: str,
) -> tuple[float, list[int]] | None:
    """Fallback ordered subsequence across the whole relative path."""
    fold_to_orig: list[int] | None = None
    if len(rel_lower) != len(rel_orig):
        rel_lower, fold_to_orig = _casefold_with_map(rel_orig)
    matched: list[int] = []
    pos = 0
    score = 2.0
    prev_idx = -2
    for ch in q_flat:
        found = rel_lower.find(ch, pos)
        if found == -1:
            return None
        orig_found = _map_idx(found, fold_to_orig)
        if found == prev_idx + 1:
            score += 2.0
        elif orig_found == 0 or rel_orig[orig_found - 1] in ("/", "_", "-", "."):
            score += 3.0
        else:
            score -= 0.5
        matched.append(orig_found)
        prev_idx = found
        pos = found + 1
    return (score, matched)


def _split_segments_with_offsets(rel_path: str) -> list[tuple[str, str, int, list[int] | None]]:
    body = rel_path[:-1] if rel_path.endswith("/") else rel_path
    out: list[tuple[str, str, int, list[int] | None]] = []
    offset = 0
    for seg in body.split("/"):
        if seg:
            seg_folded, fold_to_orig = _casefold_with_map(seg)
            out.append((seg, seg_folded, offset, fold_to_orig))
        offset += len(seg) + 1
    return out


def _score_path(
    q_segs: Sequence[str],
    q_flat: str,
    rel_path: str,
    rel_lower: str,
) -> tuple[float, tuple[tuple[int, int], ...]] | None:
    """Score ``rel_path`` against parsed query segments, returning ``(score, spans)`` or ``None``."""
    # Cheap prefilter: all query characters must occur in order in rel_lower
    pos = 0
    for ch in q_flat:
        found = rel_lower.find(ch, pos)
        if found == -1:
            return None
        pos = found + 1

    segs = _split_segments_with_offsets(rel_path)
    if not segs:
        return None

    last_seg_idx = len(segs) - 1

    if len(q_segs) == 1:
        q0 = q_segs[0]
        # Prefer matching the basename first
        base_orig, base_lower, base_off, base_map = segs[last_seg_idx]
        base_hit = _match_segment(
            q0,
            base_orig,
            base_lower,
            base_off,
            is_basename=True,
            fold_to_orig=base_map,
        )
        if base_hit is not None:
            sc, idxs = base_hit
            return (sc + 12.0, _merge_spans(idxs))

        # Try matching any earlier directory segment (preferring closer to basename)
        for seg_idx in range(last_seg_idx - 1, -1, -1):
            s_orig, s_lower, s_off, s_map = segs[seg_idx]
            hit = _match_segment(
                q0,
                s_orig,
                s_lower,
                s_off,
                is_basename=False,
                fold_to_orig=s_map,
            )
            if hit is not None:
                sc, idxs = hit
                return (sc, _merge_spans(idxs))

        # Fallback: cross-segment subsequence
        full_hit = _match_subsequence_full(q_flat, rel_path, rel_lower)
        if full_hit is not None:
            sc, idxs = full_hit
            return (sc, _merge_spans(idxs))
        return None

    # Multi-segment query: ordered alignment of q_segs onto path segments
    n_q = len(q_segs)
    n_p = len(segs)
    if n_q > n_p:
        return None

    # Small DP over (qi, pi) to find the highest-scoring ordered segment alignment
    # where q_segs[qi] matches segs[pi].
    best_dp: dict[tuple[int, int], tuple[float, list[int]]] = {}

    for qi in range(n_q):
        q_seg = q_segs[qi]
        min_pi = qi
        max_pi = n_p - (n_q - qi)
        for pi in range(min_pi, max_pi + 1):
            s_orig, s_lower, s_off, s_map = segs[pi]
            seg_hit = _match_segment(
                q_seg,
                s_orig,
                s_lower,
                s_off,
                is_basename=(pi == last_seg_idx),
                fold_to_orig=s_map,
            )
            if seg_hit is None:
                continue
            seg_score, seg_idxs = seg_hit
            if qi == 0:
                best_dp[(qi, pi)] = (seg_score, seg_idxs)
            else:
                best_prev_score: float | None = None
                best_prev_idxs: list[int] | None = None
                for prev_pi in range(qi - 1, pi):
                    prev = best_dp.get((qi - 1, prev_pi))
                    if prev is None:
                        continue
                    gap_pen = (pi - prev_pi - 1) * 1.5
                    cand_score = prev[0] + seg_score - gap_pen
                    if best_prev_score is None or cand_score > best_prev_score:
                        best_prev_score = cand_score
                        best_prev_idxs = prev[1]
                if best_prev_score is not None and best_prev_idxs is not None:
                    best_dp[(qi, pi)] = (best_prev_score, [*best_prev_idxs, *seg_idxs])

    best_final: tuple[float, list[int]] | None = None
    for pi in range(n_q - 1, n_p):
        cand = best_dp.get((n_q - 1, pi))
        if cand is None:
            continue
        # Bonus when the final query segment aligns with the basename
        final_bonus = 10.0 if pi == last_seg_idx else 0.0
        total = cand[0] + final_bonus
        if best_final is None or total > best_final[0]:
            best_final = (total, cand[1])

    if best_final is None:
        return None
    return (best_final[0], _merge_spans(best_final[1]))


def _parse_porcelain_z(raw: bytes) -> dict[str, Literal["", "M", "A", "?"]]:
    statuses: dict[str, Literal["", "M", "A", "?"]] = {}
    if not raw:
        return statuses
    parts = raw.split(b"\x00")
    idx = 0
    while idx < len(parts):
        entry = parts[idx]
        idx += 1
        if len(entry) < 4:
            continue
        try:
            decoded = entry.decode("utf-8", errors="surrogateescape")
        except UnicodeDecodeError:
            continue
        xy = decoded[:2]
        rel = decoded[3:].replace("\\", "/")
        # Renames / copies emit an extra NUL-terminated original path right after
        if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
            idx += 1
        if not rel:
            continue
        if "?" in xy:
            st: Literal["", "M", "A", "?"] = "?"
        elif "A" in xy:
            st = "A"
        elif any(ch in xy for ch in ("M", "R", "C", "T", "U")):
            st = "M"
        else:
            st = ""
        if st:
            statuses[rel] = st
    return statuses


class PathIndex:
    """Thread-safe, ``.gitignore``-aware workspace file index with fuzzy search."""

    def __init__(
        self,
        cwd: Path | str | None = None,
        *,
        max_files: int = MAX_INDEX_FILES,
    ) -> None:
        self._cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
        self._max_files = max(1, max_files)
        self._lock = threading.Lock()
        self._entries: tuple[PathEntry, ...] = ()
        self._entries_lower: tuple[str, ...] = ()
        self._dir_set: frozenset[str] = frozenset()
        self._file_count: int = 0
        self._is_git: bool = False
        self._git_branch: str = ""
        self._loaded: bool = False
        self._dirty: bool = True
        self._generation: int = 0
        self._scan_seq: int = 0
        self._published_scan_seq: int = 0
        self._dirty_seq: int = 0
        self._inflight_refresh: tuple[asyncio.AbstractEventLoop, asyncio.Task[None]] | None = None
        self._last_refresh: float = 0.0
        self._seq: int = 0
        self._agent_touched: dict[str, int] = {}
        self._mentioned: dict[str, int] = {}

    @property
    def cwd(self) -> Path:
        return self._cwd

    @property
    def loaded(self) -> bool:
        with self._lock:
            return self._loaded

    @property
    def dirty(self) -> bool:
        with self._lock:
            return self._dirty

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def is_git(self) -> bool:
        with self._lock:
            return self._is_git

    @property
    def git_branch(self) -> str:
        with self._lock:
            return self._git_branch

    @property
    def file_count(self) -> int:
        with self._lock:
            return self._file_count

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def _normalize_rel(self, path: str | Path) -> str:
        raw = str(path).strip()
        if not raw:
            return ""
        p = Path(raw)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(self._cwd).as_posix()
            except ValueError:
                return ""
        else:
            rel = raw.replace("\\", "/")
            while rel.startswith("./"):
                rel = rel[2:]
        return rel.strip("/")

    def record_agent_touched(self, path: str | Path) -> None:
        """Boost a workspace file recently read or edited by the agent (``●``)."""
        rel = self._normalize_rel(path)
        if not rel:
            return
        with self._lock:
            self._seq += 1
            self._agent_touched[rel] = self._seq
            self._generation += 1

    def record_mentioned(self, path: str | Path) -> None:
        """Boost a workspace file recently mentioned or selected by the user."""
        rel = self._normalize_rel(path)
        if not rel:
            return
        with self._lock:
            self._seq += 1
            self._mentioned[rel] = self._seq
            if len(self._mentioned) > _MAX_MENTIONED_HISTORY:
                oldest = min(self._mentioned, key=self._mentioned.__getitem__)
                self._mentioned.pop(oldest, None)
            self._generation += 1

    def invalidate(self) -> None:
        """Mark the cached file listing dirty so the next background refresh rescans."""
        with self._lock:
            self._dirty = True
            self._scan_seq += 1
            self._dirty_seq = self._scan_seq
            self._generation += 1

    def stat_size(self, rel_path: str) -> int | None:
        """Lazily stat a single indexed file's byte size (returns ``None`` on error)."""
        try:
            st = (self._cwd / rel_path).stat()
            return st.st_size
        except OSError:
            return None

    def _discover_git(
        self,
    ) -> tuple[list[str], dict[str, Literal["", "M", "A", "?"]], str] | None:
        try:
            ls_proc = subprocess.run(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=self._cwd,
                capture_output=True,
                timeout=GIT_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if ls_proc.returncode != 0:
            return None

        files: list[str] = []
        seen: set[str] = set()
        for raw_item in ls_proc.stdout.split(b"\x00"):
            if not raw_item:
                continue
            rel = raw_item.decode("utf-8", errors="surrogateescape").replace("\\", "/").strip("/")
            if not rel or rel in seen:
                continue
            seen.add(rel)
            files.append(rel)
            if len(files) >= self._max_files:
                break

        statuses: dict[str, Literal["", "M", "A", "?"]] = {}
        try:
            st_proc = subprocess.run(
                ["git", "status", "--porcelain", "-z"],
                cwd=self._cwd,
                capture_output=True,
                timeout=GIT_TIMEOUT_SECONDS,
                check=False,
            )
            if st_proc.returncode == 0:
                statuses = _parse_porcelain_z(st_proc.stdout)
        except (OSError, subprocess.TimeoutExpired):
            pass

        branch = ""
        try:
            br_proc = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=self._cwd,
                capture_output=True,
                timeout=0.5,
                check=False,
            )
            if br_proc.returncode == 0:
                branch = br_proc.stdout.decode("utf-8", errors="ignore").strip()
        except (OSError, subprocess.TimeoutExpired):
            pass

        return (files, statuses, branch)

    def _discover_scandir(self) -> tuple[list[str], set[str]]:
        """``.gitignore``-aware ``os.scandir`` fallback capped at ``self._max_files``."""
        root_rules = _parse_gitignore(self._cwd / ".gitignore")
        files: list[str] = []
        dirs: set[str] = set()

        # Stack of (directory_path, rel_prefix, active_rules)
        stack: list[tuple[Path, str, tuple[_IgnoreRule, ...]]] = [
            (self._cwd, "", tuple(root_rules))
        ]

        while stack and len(files) < self._max_files:
            cur_dir, rel_prefix, rules = stack.pop()
            local_rules = rules
            if rel_prefix:
                nested_gi = cur_dir / ".gitignore"
                if nested_gi.is_file():
                    extra = _parse_gitignore(nested_gi)
                    if extra:
                        local_rules = (*rules, *extra)
            try:
                with os.scandir(cur_dir) as it:
                    entries = list(it)
            except OSError:
                continue

            sub_dirs: list[tuple[Path, str, tuple[_IgnoreRule, ...]]] = []
            for entry in entries:
                name = entry.name
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_dir and name in DEFAULT_SKIP_DIRS:
                    continue
                rel_posix = f"{rel_prefix}/{name}" if rel_prefix else name
                if local_rules and _matches_gitignore(rel_posix, name, is_dir, local_rules):
                    continue
                if is_dir:
                    dirs.add(f"{rel_posix}/")
                    sub_dirs.append((Path(entry.path), rel_posix, local_rules))
                else:
                    try:
                        if entry.is_file(follow_symlinks=False):
                            is_reg = True
                        elif entry.is_symlink():
                            st = os.stat(entry.path)
                            is_reg = stat.S_ISREG(st.st_mode)
                        else:
                            is_reg = False
                    except OSError:
                        continue
                    if not is_reg:
                        continue
                    files.append(rel_posix)
                    if len(files) >= self._max_files:
                        break
            # Reverse push so traversal order is deterministic
            for sub in reversed(sub_dirs):
                stack.append(sub)

        return (files, dirs)

    def refresh_sync(self) -> None:
        """Synchronously rescan the workspace via git (or ``scandir`` fallback)."""
        with self._lock:
            self._scan_seq += 1
            my_seq = self._scan_seq

        git_result = self._discover_git()
        if git_result is not None:
            files, statuses, branch = git_result
            is_git = True
            extra_dirs: set[str] = set()
        else:
            files, extra_dirs = self._discover_scandir()
            statuses = {}
            branch = ""
            is_git = False

        # Synthesize parent directory entries and propagate git modified/added status
        dir_status: dict[str, Literal["", "M", "A", "?"]] = {d: "" for d in extra_dirs}
        entries: list[PathEntry] = []
        for rel in files:
            st = statuses.get(rel, "")
            entries.append(PathEntry(rel_path=rel, is_dir=False, git_status=st, size_bytes=None))
            # Register parent directories
            slash = rel.rfind("/")
            while slash != -1:
                parent = rel[: slash + 1]
                prev_st = dir_status.get(parent)
                if prev_st is None:
                    dir_status[parent] = st if st in ("M", "A") else ""
                elif st == "M" and prev_st != "M":
                    dir_status[parent] = "M"
                elif st == "A" and prev_st == "":
                    dir_status[parent] = "A"
                slash = rel.rfind("/", 0, slash)

        for d_rel, d_st in sorted(dir_status.items()):
            entries.append(PathEntry(rel_path=d_rel, is_dir=True, git_status=d_st, size_bytes=None))

        entries_tuple = tuple(entries)
        entries_lower = tuple(e.rel_path.casefold() for e in entries_tuple)
        dir_set = frozenset(dir_status.keys())

        with self._lock:
            if my_seq < self._published_scan_seq:
                return
            self._published_scan_seq = my_seq
            self._entries = entries_tuple
            self._entries_lower = entries_lower
            self._dir_set = dir_set
            self._file_count = len(files)
            self._is_git = is_git
            self._git_branch = branch
            self._loaded = True
            if self._dirty_seq <= my_seq:
                self._dirty = False
            self._generation += 1
            self._last_refresh = time.monotonic()

    async def refresh_async(self) -> None:
        """Asynchronously refresh the workspace index off the event loop (single-flight)."""
        loop = asyncio.get_running_loop()
        with self._lock:
            inflight = self._inflight_refresh
            if inflight is not None and inflight[0] is loop and not inflight[1].done():
                task = inflight[1]
            else:
                task = loop.create_task(asyncio.to_thread(self.refresh_sync))
                self._inflight_refresh = (loop, task)
        try:
            await asyncio.shield(task)
        finally:
            with self._lock:
                if (
                    self._inflight_refresh is not None
                    and self._inflight_refresh[1] is task
                    and task.done()
                ):
                    self._inflight_refresh = None

    @staticmethod
    def _normalize_dir_prefix(dir_prefix: str) -> str:
        norm = dir_prefix.strip().replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        norm = norm.strip("/")
        return f"{norm}/" if norm else ""

    def has_directory(self, dir_prefix: str) -> bool:
        """Return True when ``dir_prefix`` is a known indexed directory."""
        norm = self._normalize_dir_prefix(dir_prefix)
        if not norm:
            return False
        with self._lock:
            return norm in self._dir_set

    def list_directory_children(
        self,
        dir_prefix: str,
        child_filter: str = "",
        *,
        limit: int = 50,
        include_dirs: bool = True,
    ) -> list[PathMatch]:
        """List direct children under indexed directory ``dir_prefix``.

        Never returns ``dir_prefix`` itself. Subdirectories come first (with trailing ``/``),
        followed by files, filtered by ``child_filter`` if non-empty and ranked by
        ``touched_by_agent`` → git status → alphabetical (or fuzzy score when filtered).
        """
        if limit <= 0:
            return []
        norm_dir = self._normalize_dir_prefix(dir_prefix)
        if not norm_dir:
            return []

        with self._lock:
            if not self._loaded or norm_dir not in self._dir_set:
                return []
            entries = self._entries
            touched = dict(self._agent_touched)
            mentioned = dict(self._mentioned)

        mentioned_ordered = sorted(mentioned.items(), key=lambda kv: kv[1], reverse=True)
        recent_ranks: dict[str, int] = {rel: idx for idx, (rel, _) in enumerate(mentioned_ordered)}

        cf_clean = child_filter.strip().replace("\\", "/").strip("/")
        cf_lower = cf_clean.casefold()
        prefix_len = len(norm_dir)

        git_order = {"M": 0, "A": 1, "?": 2, "": 3}
        scored_children: list[tuple[tuple[object, ...], PathMatch]] = []

        for entry in entries:
            if entry.is_dir and not include_dirs:
                continue
            rel = entry.rel_path
            if rel == norm_dir or not rel.startswith(norm_dir):
                continue
            rem = rel[prefix_len:]
            if not rem:
                continue
            if entry.is_dir:
                if not rem.endswith("/") or "/" in rem[:-1]:
                    continue
                child_name = rem[:-1]
            else:
                if "/" in rem:
                    continue
                child_name = rem

            spans: tuple[tuple[int, int], ...] = ()
            match_score = 0.0
            if cf_lower:
                child_folded, fold_to_orig = _casefold_with_map(child_name)
                seg_hit = _match_segment(
                    cf_lower,
                    child_name,
                    child_folded,
                    prefix_len,
                    is_basename=True,
                    fold_to_orig=fold_to_orig,
                )
                if seg_hit is None:
                    continue
                match_score, idxs = seg_hit
                spans = _merge_spans(idxs)

            rel_key = rel.rstrip("/")
            is_touched = rel_key in touched
            r_rank = recent_ranks.get(rel_key)
            g_rank = git_order.get(entry.git_status, 3)

            if cf_lower:
                sort_key: tuple[object, ...] = (
                    -match_score,
                    0 if entry.is_dir else 1,
                    0 if is_touched else 1,
                    g_rank,
                    rel.casefold(),
                )
            else:
                sort_key = (
                    0 if entry.is_dir else 1,
                    0 if is_touched else 1,
                    g_rank,
                    rel.casefold(),
                )

            scored_children.append(
                (
                    sort_key,
                    PathMatch(
                        entry=entry,
                        score=match_score,
                        spans=spans,
                        touched_by_agent=is_touched,
                        recent_rank=r_rank,
                    ),
                )
            )

        scored_children.sort(key=lambda pair: pair[0])
        return [m for _, m in scored_children[:limit]]

    def search(
        self,
        query: str,
        *,
        limit: int = 50,
        include_dirs: bool = True,
    ) -> list[PathMatch]:
        """Search workspace paths using ordered path-segment fuzzy matching.

        Never blocks on filesystem discovery: returns ``[]`` if not loaded yet.
        An empty query returns recent & relevant entries ordered by:
        ``touched_by_agent`` (``●``) → git modified/added (``M``/``A``) → recently mentioned
        → top-level workspace entries.
        """
        with self._lock:
            if not self._loaded:
                return []
            entries = self._entries
            entries_lower = self._entries_lower
            touched = dict(self._agent_touched)
            mentioned = dict(self._mentioned)

        if not entries or limit <= 0:
            return []

        # Build recent rank mapping (0 = most recent)
        mentioned_ordered = sorted(mentioned.items(), key=lambda kv: kv[1], reverse=True)
        recent_ranks: dict[str, int] = {rel: idx for idx, (rel, _) in enumerate(mentioned_ordered)}

        q_clean = query.strip().replace("\\", "/")
        if not q_clean or q_clean == "/":
            return self._empty_query_results(
                entries,
                touched=touched,
                recent_ranks=recent_ranks,
                limit=limit,
                include_dirs=include_dirs,
            )

        q_lower = q_clean.casefold()
        q_segs = [seg for seg in q_lower.split("/") if seg]
        if not q_segs:
            return self._empty_query_results(
                entries,
                touched=touched,
                recent_ranks=recent_ranks,
                limit=limit,
                include_dirs=include_dirs,
            )
        q_flat = "".join(q_segs)
        wants_test = "test" in q_lower

        matches: list[PathMatch] = []
        for entry, rel_lower in zip(entries, entries_lower, strict=True):
            if entry.is_dir and not include_dirs:
                continue
            scored = _score_path(q_segs, q_flat, entry.rel_path, rel_lower)
            if scored is None:
                continue
            base_score, spans = scored
            depth = entry.rel_path.rstrip("/").count("/")
            score = base_score - depth * 0.8 - len(entry.rel_path) * 0.04
            if not wants_test and (rel_lower.startswith("tests/") or "/tests/" in rel_lower):
                score *= 0.9
            if entry.is_dir:
                score -= 1.0

            rel_key = entry.rel_path.rstrip("/")
            is_touched = rel_key in touched
            r_rank = recent_ranks.get(rel_key)
            if is_touched:
                score = score * 1.35 + 15.0
            if entry.git_status in ("M", "A"):
                score = score * 1.25 + 8.0
            if r_rank is not None:
                score = score * 1.15 + max(1.0, 5.0 - r_rank * 0.25)

            matches.append(
                PathMatch(
                    entry=entry,
                    score=score,
                    spans=spans,
                    touched_by_agent=is_touched,
                    recent_rank=r_rank,
                )
            )

        matches.sort(key=lambda m: (-m.score, len(m.entry.rel_path), m.entry.rel_path))
        return matches[:limit]

    @staticmethod
    def _empty_query_results(
        entries: Sequence[PathEntry],
        *,
        touched: dict[str, int],
        recent_ranks: dict[str, int],
        limit: int,
        include_dirs: bool,
    ) -> list[PathMatch]:
        ranked: list[PathMatch] = []
        for entry in entries:
            if entry.is_dir and not include_dirs:
                continue
            rel_key = entry.rel_path.rstrip("/")
            t_seq = touched.get(rel_key)
            is_touched = t_seq is not None
            r_rank = recent_ranks.get(rel_key)
            depth = rel_key.count("/")

            if is_touched:
                score = 1000.0 + float(t_seq or 0)
            elif entry.git_status == "M" and not entry.is_dir:
                score = 520.0 - depth * 2.0
            elif entry.git_status == "A" and not entry.is_dir:
                score = 500.0 - depth * 2.0
            elif r_rank is not None:
                score = 350.0 - float(r_rank)
            elif entry.git_status == "?" and not entry.is_dir:
                score = 220.0 - depth * 2.0
            else:
                # Top-level entries ahead of deeper entries
                score = 100.0 - depth * 15.0 - (2.0 if entry.is_dir else 0.0)

            ranked.append(
                PathMatch(
                    entry=entry,
                    score=score,
                    spans=(),
                    touched_by_agent=is_touched,
                    recent_rank=r_rank,
                )
            )

        ranked.sort(key=lambda m: (-m.score, len(m.entry.rel_path), m.entry.rel_path))
        return ranked[:limit]


__all__ = [
    "DEFAULT_SKIP_DIRS",
    "GIT_TIMEOUT_SECONDS",
    "MAX_INDEX_FILES",
    "PathEntry",
    "PathIndex",
    "PathMatch",
    "elide_path_segments",
    "format_file_size",
]
