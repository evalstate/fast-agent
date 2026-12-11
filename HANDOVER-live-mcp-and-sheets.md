# Handover: `--live` Sheet Height Stability & `/mcp` Inspector Redesign

## 1. Completed & Verified on Disk (Tests + Ruff + `ty` Passing)

### A. Sheet & Completion Height Stabilization (Complete)
All interactive bottom sheets and inline completion menus have been stabilized so they do not bounce or shrink across filter keystrokes, tab switches, folding, `?` toggles, or sub-views:
- `src/fast_agent/ui/sheet_primitives.py`: Added `min_rows: int = 0` and `fill_height: bool = False` to `SheetFrame`.
- `src/fast_agent/ui/live/sheet_host.py`:
  - `layout_frame(...)` honours `fill_height` and `min_rows` across all 6 layout branches (split-pane `│` gutter extended down to `bottom_lines`, mid-width stacked drawer `── title ──` kept stationary, single-pane preview anchored at bottom).
  - `SheetHost` tracks `set_viewport_cols(cols)` and `note_rendered_rows(count, *, cols, max_rows)` high-water floor (reset on terminal resize) while keeping `host.frame()` zero-arg compatible.
  - `ListSheet`, `TextSheet`, and `ElicitationInteractiveSheet` set bounded `min_rows`.
- `src/fast_agent/ui/prompt/completion_adapter.py`, `src/fast_agent/ui/live/widgets.py`, `src/fast_agent/ui/live/stream_session.py`, `src/fast_agent/ui/live/sheets.py`:
  - `completion_frame(..., min_rows=...)` + high-water row tracking in `LiveComposer` and `LiveStreamSession` while completion candidates are open (reset to `0` on close).
- `fill_height=True` / `min_rows` enabled across all domain sheets:
  - `ToolCapabilitySheet`, `EventsPickerSheet`, `McpServerSheet` (`src/fast_agent/ui/live/picker_sheets.py`)
  - `FindFileSheet` (`src/fast_agent/ui/live/find_file_sheet.py`)
  - `ModelPickerSheet` (`src/fast_agent/ui/live/model_picker_sheet.py` — all 3 sub-views)
  - `SkillCapabilitySheet` (`src/fast_agent/ui/live/skill_sheet.py` — list/input + reader views, plus wrapped new MCP runtime-skill warning/hint lines)
  - `HistorySearchSheet`, `QueueSheet` (`src/fast_agent/ui/live/composer_sheets.py`)
  - `A2AAgentSheet` (`src/fast_agent/ui/live/a2a_sheet.py` — browse + connect views)
  - `ToolReviewSheet` (`src/fast_agent/ui/live/review_sheet.py` — `min_rows` across all items + `r` note mode)
  - `OAuthCallbackSheet` (`src/fast_agent/ui/live/oauth_sheet.py` — `min_rows`)
- Bonus `/tools` fixes in `src/fast_agent/ui/live/picker_sheets.py`:
  - `_cache_age_seconds` handles `time.monotonic()` vs `time.time()` (`warm 12s` instead of `warm 498998h`).
  - Wrapped multi-line `entry.description` and plugin `provides` in `ToolCapabilitySheet._build_detail`.
- Tests added in `tests/unit/fast_agent/ui/live/test_sheet_frame_v2.py` (all passing).

### B. `/mcp` Split Tabs & Enriched `ServerStatus` (Phase 1 on Disk)
- `src/fast_agent/ui/live/picker_sheets.py` (`McpServerSheet`):
  - Actionable unfolded child rows (`error`, `connection`, `capabilities`, `activity`, `events`, `skills`) where `Enter`/`Space`/`→` opens `[connection]`, `[activity]`, `/events select`, or `/skills available --registry <srv>`.
  - Split `[connection]` and `[activity]` tabs (`←`/`→`, `Tab`/`Shift+Tab`, `i`/`a`, `[`/`]` server cycling).
- `src/fast_agent/mcp/aggregator_status.py` (`ServerStatus`):
  - Already enriched on disk (zero extra RPCs) with:
    - `endpoint: str | None` (sanitized URL `scheme://host[:port]/path` or safe stdio `command [first_arg]`)
    - `auth_mode: str | None` (`"oauth"`, `"oauth · hf"`, `"bearer"`, `"header"`)
    - `tools_count: int | None` & `tool_cache_mode: str | None`
    - `prompts_count: int | None`
    - `skills_count: int | None` & `skills_policy: str | None` (`"disabled"` / `"static_only"`)

---

## 2. `/mcp` Split-Tab Layout Polish (Completed & Verified on Disk)

The user reviewed live screenshots of the new `/mcp` `[connection]` and `[activity]` tabs and asked for two layout improvements in `src/fast_agent/ui/live/mcp_inspector.py` (`build_mcp_view_lines`) + unfolded row counts in `picker_sheets.py`:

1. **`[connection]` tab — Cleaner full-width `connection` + structured `capabilities` grid with counts**:
   - Current `[connection]` puts a short 4-row `connection` block on the left and a narrow `capabilities` list on the right with a wrapped `○ prompts · resources · logging · completions · experimental · skills · tasks · ui` blob and no counts (`# tools`, `# skills`, `# prompts`).
   - Replace `tab="connection"` in `build_mcp_view_lines(...)` with:
     - Top: Full-width `connection ──────` rule with a balanced 2-column key-value layout (`server`, `endpoint`, `client` on left; `protocol`, `session` if legacy, `health`, `auth`/`cache` on right; stack to 1-col at `cols < 88`). Keep `attention` full-width above when present.
     - Bottom: Full-width `capabilities ──────` rule with a clean 3-column aligned grid at `cols >= 104` (2-col at `72..103`, 1-col at `<72`):
       - **Column 1 (`server primitives`)**: `tools` (`53 · listChanged` / `53` / `—`), `skills` (`4 live · directoryRead` / `live` / `disabled in config` / `—`), `prompts` (`2` / `—`), `resources` (`subscribe · listChanged` / `enabled` / `—`).
       - **Column 2 (`extensions & features`)**: `instructions` (`in system prompt` / `not in prompt` / `disabled` / `—`), `events` (`2 active` / `available` / `—`), `tasks` (`1 active` / `available` / `—`), `ui` (`2 resources` / `1 warning` / `—`), plus `logging`/`completions` only when advertised.
       - **Column 3 (`client policy`)**: `elicitation` (`forms` / `auto-cancel` / `off`), `sampling` (`auto` / `configured` / `off`), `roots` (`2 configured` / `none`), plus `spoof` only when `spoofing_enabled` is True.
   - Also surface `tools_count` / `skills_count` in `_server_detail_rows` (`picker_sheets.py`) when present (e.g., `skills` child row meta: `f"{status.skills_count} live at runtime"`).

2. **`[activity]` tab — Comfortable full-width timeline on top + activity summary table underneath**:
   - Current `[activity]` puts `channels` and `activity` side-by-side, squeezing the timeline into 24 tight 1-cell dots (`······················◆·`) and repeating static `events: available` / `skills: live` lines on the right.
   - Replace `tab="activity"` in `build_mcp_view_lines(...)` with:
     - **Top (`channels ─ <transport>`)**: Full-width layout! On wide terminals (`cols >= 96`), render spaced 2-cell buckets (`· · · ... ◆ ·`) with start / midpoint / `now` scale labels (`12m ... 6m ... now`), an explicit `state` column (`open`, `no session`, `not advertised`, `not observed`, `405 not allowed`, `error`), aligned `req` / `resp` / `notif` (and `ping` on legacy) columns (`—` on inactive channels), and a `last` column from `channel.last_message_at`. Fall back to compact 1-cell buckets on narrower terminals (`< 96` cols) so `48` cols still never overflows.
     - **Underneath (`activity`)**: Full-width summary table!
       - Rule header with headline stats (`activity ──── 6 calls · last activity 1s ago`, plus reconnects if any).
       - Clean aligned RPC method table (`method`, `calls`, `share` — 2-up side-by-side at `cols >= 88` when `>= 2` methods, 1-up otherwise; `no RPC calls recorded yet` when empty).
       - Live subsystem table (`subsystem`, `state`, `active`, `processed`, `issues`) underneath **only** when runtime subsystems have active state (`ev.has_subscriptions`, `tk.has_tasks`, or legacy `ping`), omitting static capability hints that already live on `[connection]`.

3. **Keep Plain-Text Report Intact & Update Tests**:
   - Keep `INSPECT_WIDTH = 70`, `build_mcp_inspection(...)`, and `render_mcp_report_text(...)` backward-compatible for `Ctrl+Y` copy / `p` print / `test_mcp_inspector_preserves_all_classic_nuances_within_50_cells`.
   - Update `tests/unit/fast_agent/ui/live/test_mcp_inspector.py` for the stacked `[connection]` grid (including `tools_count` / `skills_count` / `endpoint`) and stacked `[activity]` spaced timeline + method/subsystem summary table.
   - Note: Do **not** revert unrelated uncommitted files in the working tree (another developer has active changes on MCP skills). Run `uv run pytest tests/unit/fast_agent/ui/live/test_mcp_inspector.py tests/unit/fast_agent/ui/live/test_sheet_frame_v2.py -q`, `uv run ruff check`, and `uv run ty check`.
