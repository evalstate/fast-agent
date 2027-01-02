# Dependency Update Exceptions

This file tracks places where `fast-agent` relies on private/internal APIs or
version-specific workarounds in third-party libraries.

When upgrading any dependency listed below:
1. Re-check whether the referenced private attributes, imports, or behavioral
   assumptions still hold (and run `uv run scripts/typecheck.py` plus the listed
   targeted tests).
2. Re-check whether upstream has fixed the underlying issue or exposed a public
   API so the workaround can be simplified or removed.
3. Update or remove the entry here when the workaround changes.

---

## `huggingface_hub`

- **CLI profile selection (`src/fast_agent/utils/huggingface_hub.py`)**:
  Hub 2.9 reads `HF_PROFILE` at import, before some CLI commands are parsed.
  `use_huggingface_profile` uses `huggingface_hub.utils._auth._set_profile`
  (the selector used by `hf --profile`) to validate and switch the in-memory
  profile, then restores `_auth._PROFILE` on command exit. This is process-wide,
  not a per-request switch. Never use `auth_switch` here: it changes the saved login.
  - On upgrade, look for a public scoped profile selector and recheck that
    `get_token()` and existing `HfApi` instances honor the selection.
  - Tests: `tests/unit/fast_agent/cli/test_agent_profile.py`.

---

## `typer`

- **Lazy commands and omitted `go` (`src/fast_agent/cli/main.py`, `src/fast_agent/cli/routing.py`)**:
  Typer 0.35.0 uses its vendored `typer._click` command/context types. The
  root registers help-only commands for lazy help and typo suggestions, then
  resolves the selected Typer app once. Routing and terminal resume replay use
  `TyperOption` spellings, flag/count behavior and `nargs` to skip literal values.
  Typer still requires a value for a non-flag option, so `go` expands bare
  `--model`, `--models` and `--resume` before parsing.
  - On upgrade, recheck the group/command `parse_args` and `get_command` hooks,
    help and suggestions, and whether optional values are supported natively.
    Run `tests/unit/fast_agent/commands/test_cli_main_routing.py`,
    `tests/unit/fast_agent/cli/test_lazy_root_help.py` and
    `tests/unit/fast_agent/integrations/test_program_resume.py`.

---

## `rich`

- **Reusing the progress display (`src/fast_agent/ui/progress/display.py`)**
  - Rich 15 retains nesting across restarts and pops the last renderer on
    stop. Reusing a progress display while a stream unwinds can register it
    twice and make refresh recurse into itself. Check `Console._live_stack`
    before starting or resuming progress. A later event retries the start.
  - On upgrade, check for a public way to tell whether the console is busy
    and whether it supports restarting nested displays in a different order.
  - Tests in `tests/unit/fast_agent/ui/test_rich_progress.py` cover restarting
    after a nested display and resuming after a stream unwinds.

- **Live transcript writes (`src/fast_agent/ui/progress/display.py`)**
  - `print_transcript()` holds `Live._lock` across `Console.print()`. The Live
    render hook otherwise releases its lock after capturing the cursor reset,
    before render/write, so a concurrent refresh can change the active frame height.
  - Check on upgrade: verify the lock is still reentrant and shared by refresh,
    or migrate to a public atomic print operation.
  - Tests: `tests/unit/fast_agent/ui/test_rich_progress.py` and
    `tests/unit/fast_agent/ui/test_ptc_tool_display.py`.

---

## `uvloop`

- **Python 3.13 only (`pyproject.toml`)**: keep `uvloop==0.22.1`. Both 0.23.0 and
  0.24.0 forward `eager_start` to the task factory on 3.13, where the standard
  `asyncio.eager_task_factory` installed by Textual does not accept it. This
  breaks Workbench startup and shutdown. Before unifying the pins, run
  `uv run --python 3.13 pytest tests/unit/fast_agent/ui/live/test_live_nonblocking_tty_and_signatures.py`
  on Linux with the candidate version.
- **Blocking mode for PTYs (`src/fast_agent/ui/live/stream_terminal.py`, `ui/terminal_streams.py`)**
  - `uvloop.add_reader()` can set `O_NONBLOCK` on the file description shared by
    stdin, stdout and stderr. Large frames then risk stopping Textual's writer.
    `ensure_blocking_tty_outputs()` separates terminal writes before registering
    the reader. `ScrollbackTerminal` restores the original stdin flags and TTY
    attributes on exit and before handing the terminal to an editor or plugin.
    Plain line input and plugin sessions use `preserve_tty_blocking()` around
    their own readers so the shell gets its original flags even after cancellation.
    Recheck quiet mode, chat, plugins and standalone sheets with a shared PTY.

---

## `textual`

- **Fullscreen terminal driver and Workbench sticky scroll (`src/fast_agent/ui/live/fullscreen.py`, `workbench_app.py`)**
  - `StartupModelPickerApp`, `WorkbenchApp`, `StandaloneSheetApp` and `SplashPlayground`
    share `FullscreenApp` so the picker uses the same cell-coordinate taps and PTY
    size as the session it launches. Textual headless tests bypass this driver.
    Recheck with an attached mobile viewer and stale desktop `$COLUMNS`/`$LINES`.
  - Textual's Linux driver sets `_file` to `sys.__stderr__` even when redirected.
    `fullscreen_output_stream()` keeps stderr when it is a terminal and selects
    a TTY stdout when stderr is redirected. Plugin handoffs use the same stream.
    On upgrade, check that `WriterThread` still reads `_file` at startup and resume.
    Exercise the picker, workbench and a plugin with stderr redirected to a file.
    Windows uses Textual's native console driver.
  - `WorkbenchApp.on_event` maps Textual's internal `CursorPosition(x=1, y=0)`
    back to Shift+F3 in fullscreen. The xterm sequence `CSI 1;2R` is identical
    to a cursor report, which fullscreen does not request. Recheck on upgrade
    if Textual changes key parsing or starts querying the fullscreen cursor.
  - `_FullscreenXTermParser` overrides `XTermParser._sequence_to_key_events`
    only for ESC CR/LF and xterm `CSI 27;2;13~` / `CSI 27;3;13~`. Textual 8.2.8
    loses Alt on ESC CR/LF and parses the xterm sequences as Kitty text rather
    than Shift/Alt+Enter. On upgrade, recheck the hook and remove it once
    stock `XTermParser` passes `test_fullscreen_newline_transport.py`.
  - `_HangupSafeLinuxDriver` subclasses `textual.drivers.linux_driver.LinuxDriver`
    (using `XTermParser`, `ParseError`, `parser._timeout_time`, `self.fileno`,
    `self.exit_event`, `self._writer_thread`, and `self._app._post_message`) so:
    1. stdin EOF (`b""` on `/dev/null` or revoked PTY) and `OSError` (`EIO` on closed
       PTY master) exit the input thread immediately and shut down the active app
       instead of spinning `LinuxDriver.run_input_thread` at 100% CPU or blocking on
       a dead `WriterThread` queue, while using a dynamic `selector.select()` timeout
       from `parser._timeout_time` and a carry-over buffer to drop split `\x1b_G`
       Kitty APC acks. `disable_input()` closes the writer of a per-input-thread
       socket pair to wake the selector before Textual synchronously joins the thread.
       On upgrade, check that shutdown and suspend still call `disable_input()` before
       joining and that resume starts a new input thread;
    2. `_query_in_band_window_resize()` disables DEC Mode 2048 instead of querying it,
       `_enable_in_band_window_resize()` is a no-op and `_get_terminal_size()` reads
       `os.get_terminal_size(self.fileno)` (`TIOCGWINSZ`) directly before falling back
       to `shutil.get_terminal_size()`, with `SIGWINCH` / `on_app_focus` reconciling
       PTY dimensions. Drop late `\x1b[48;...t` resize events from the input parser
       and reset `XTermParser.mouse_pixels` before consuming the next token. On
       upgrade, check that the parser still yields the resize before decoding any
       subsequent mouse event in the same read; and
    3. `_enable_mouse_support()` emits `?1000h`, `?1002h`, `?1006h` alongside
       `?1003l`, `?1015l`, `?1016l` (cell-coordinate SGR click/wheel/drag without
       free-motion or pixel mouse traffic), and `start_application_mode()` /
       `resume_application_mode()` emit `?1004l` when `HC_TERMINAL_ID` is set so
       `herdr-core` does not forward per-viewer `\x1b[O` blurs while another viewer
       remains focused.
  - During CLI startup, `write()` replaces the successful picker's standalone
    `\x1b[?1049l` with a footer and skips the workbench's matching `\x1b[?1049h`.
    Check on upgrade that LinuxDriver still sends these separately, restores input
    independently, and the first workbench frame covers the entire screen without
    an extra post-mount clear. Picker input polls at 20 ms to bound shutdown latency.
  - `App.run_async()` installs `asyncio.eager_task_factory` on the shared event loop.
    `run_sheet_app()` in `sheets.py` restores the caller's factory when the startup
    picker or a standalone sheet exits, including cancellation. `run_workbench()`
    restores it before the mounted workbench releases agent startup and on exit.
    Recheck on Textual upgrades so MCP tasks keep the caller's scheduling semantics.
  - On hangup, `close()` avoids `WriterThread.stop()` (which can block enqueueing
    its sentinel to a dead writer) and polls the driver's `_file` and standard
    output/error descriptors for `POLLHUP` / `POLLERR`. Only disconnected outputs
    are redirected to `/dev/null`: an empty buffer can flush successfully before a
    late write makes CPython's final flush fail with exit 120. On Textual upgrades,
    recheck writer shutdown and when `App` restores its captured streams.
  - `WorkbenchApp` triggers `self._check_resize()` inside a short post-mount timer
    so real PTY dimensions override any stale `$LINES`/`$COLUMNS` captured on frame 0,
    and routes fallback wheel events (including out-of-bounds pre-resize remote/mobile
    SGR coordinates in `on_event()` and non-passthrough chrome widgets in
    `on_mouse_scroll_up()`/`on_mouse_scroll_down()`) to `#transcript-scroll` without
    double-scrolling `#transcript-scroll` or hijacking `#inspector-panel` / scrollable
    multiline `#composer-input`.
  - `_clear_and_repaint_alt_screen()` writes `\x1b[2J` through `self._driver.write(...)`
    before `refresh(repaint=True, layout=True)` when exiting an external overlay so
    residual terminal glyphs do not bleed behind `ansi_default` regions.
  - `sync_from_store()` / scroll actions inspect `VerticalScroll._anchored` together
    with `not getattr(scroll, "_anchor_released", False)` (in Textual 8.2.8,
    `ScrollView.release_anchor()` sets `_anchor_released = True` while leaving
    `_anchored = True`) and clear both via `release_anchor()` / `_anchored = False`
    alongside `scroll_end(animate=False)` so manual upward wheel/page scrolls do not
    snap back to the bottom on subsequent ticks.
  - Check on upgrade: verify `App._check_resize`, `App._driver.write`, and
    `VerticalScroll._anchored` / `_anchor_released` behavior or migrate to public
    Textual APIs if added.
  - `suspend_application_mode()` / `resume_application_mode()` track `_suspended` so
    `App.suspend()` (used for `!` subshells, fullscreen TTY commands, editors and plugin pickers)
    suppresses hangup false-positives while `_writer_thread` is stopped and re-syncs
    PTY dimensions upon resume. The shared editor and picker handoff closes the
    suspension normally even on error or cancellation. Textual 8.2.8 resumes the
    driver only after a normal return from the context manager's `yield`.
    Recheck this on upgrade.
  - Tests: `tests/integration/ui/test_live_plugin_terminal_interaction.py`, `tests/unit/fast_agent/ui/live/test_workbench_app.py`,
    `tests/unit/fast_agent/ui/live/test_standalone_sheet.py`,
    `tests/unit/fast_agent/ui/live/test_phase3_host_parity.py`,
    `tests/unit/fast_agent/ui/live/test_sheets_completions_and_views.py`,
    `tests/unit/fast_agent/ui/live/test_live_runner.py`.

- **Crash cause after `App.run_async()` (`src/fast_agent/ui/live/runner.py`)**
  - When the workbench returns `None` with a non-zero `app.return_code`, the runner
    raises instead of reporting a user exit, chaining `getattr(app, "_exception", None)`
    (private) so the original error is visible.
  - Check on upgrade: whether Textual exposes the crash exception publicly, and that
    `return_code` is still non-zero after an unhandled error.
  - Tests: `tests/unit/fast_agent/ui/live/test_workbench_wake_context.py` covers the
    wake-turn crash this guarded against.

- **Active app context check (`src/fast_agent/ui/live/workbench_app.py`)**
  - `WorkbenchApp._in_app_context()` reads `textual._context.active_app.get(None) is self`
    so sync/async boundary helpers (`_run_in_app_context`, `_await_in_app_context`) can
    marshal outside-app calls (wake pump, adopted stream turns, MCP/event-bus callbacks)
    into the captured `contextvars.Context` from `on_mount()` without re-entering when
    already inside Textual's app context.
  - Check on upgrade: verify `textual._context.active_app` still exists and holds the
    running `App` instance, or switch to a public Textual context-check API if added.
  - Tests: `tests/unit/fast_agent/ui/live/test_workbench_context_boundary.py`.

- **Inline `TextArea` editing and cursor key dispatch (`src/fast_agent/ui/live/widgets.py`)**
  - `_ComposerTextArea._dispatch_inline_edit_key()` reads the private
    `DOMNode._bindings.key_to_bindings` map and runs non-priority bindings inline via
    `await self.app.run_action(binding.action, self)` inside `_on_key`, stopping event
    propagation when handled.
  - Why: in Textual 8.2.8, `TextArea._on_key` inserts printable keys synchronously, while
    `TextArea.BINDINGS` actions run only after `Key` events bubble up to `App._on_key`.
    During rapid bursts (such as mobile IME autocorrect sending backspaces followed
    immediately by replacement characters), inline inserts overtake bubbled deletions
    and scramble the draft.
  - Check on upgrade: verify `DOMNode._bindings.key_to_bindings` and `App.run_action`
    return semantics, and check whether Textual processes `TextArea` bindings in strict
    FIFO order with printable inserts so `_dispatch_inline_edit_key()` can be removed.
  - Tests: `tests/unit/fast_agent/ui/live/test_composer_ime_key_order.py`.

- **Herdr paste and Enter ordering (`src/fast_agent/ui/live/widgets.py`)**
  - `_ComposerTextArea._on_paste()` immediately tells the workbench to consume
    Herdr's trailing Enter. Textual can deliver both events in one read, before
    the report bubbles up to the app. Waiting for that message can submit a
    draft and swallow the user's next Enter.
  - On Textual upgrades, check that `_on_paste` still runs before `_on_key` with
    `test_hc_paste_and_enter_in_one_read_preserve_draft_and_next_submit` in
    `tests/unit/fast_agent/ui/live/test_workbench_app.py`.

---

## `textual-image`

- **Private `_terminal` probe & cell-size helpers (`src/fast_agent/ui/terminal_images/probe.py`, `renderer.py`, `sixel.py`, `halfcell.py`, `src/fast_agent/cli/checks/terminal.py`)**
  - Imports private module `textual_image._terminal` (`probe_terminal`,
    `get_cell_size`, `CellSize`, `TerminalCapabilities`, `TerminalError`) and
    temporarily scopes a compatibility wrapper around its batched terminal probe
    in `probe.py`. If a live Textual `active_app` (`textual._context.active_app`)
    or `live_stdin_owned()` in `ui/terminal_streams.py` reports an active reader,
    `probe.py` populates
    `probe_terminal._result` passively from `get_tiocgwinsz()` and terminal env
    variables. This prevents a second reader from taking input during startup,
    a standalone sheet or scrollback chat. The early fullscreen
    workbench on Linux starts with this passive cache, sends `_tgp_support_query()`,
    cell-size and primary DA queries through the driver and updates the cache via
    `_parse_probe_response()` on incoming reports without waiting for a reply.
    The synchronous fullscreen fallback waits at most 500 ms for the first byte
    and keeps the library timeout for draining partial and duplicate replies.
  - Why: `textual-image 0.14.2` treats primary DA as an end marker during its
    batched probe and does not absorb duplicate Kitty graphics replies (which
    multiplexers such as `herdr-core` can emit), causing false negatives or
    leaked escape replies.
  - Check on upgrade: verify `_terminal` symbols/signatures and whether
    upstream fixed out-of-order DA / duplicate Kitty graphics reply handling.
  - Tests: `tests/unit/fast_agent/ui/` terminal-image tests (`pytest -k terminal_image`).

---

## OpenTelemetry (`otel` extra)

- **OpenLLMetry import warnings (`src/fast_agent/context.py`)**: the OpenAI
  instrumentor (0.64.2) still uses `asyncio.iscoroutinefunction` and class-based
  Pydantic configuration. Keep the two warning filters scoped to tracing setup.
  Check whether upstream has migrated before removing them.
- Keep `opentelemetry-api` in core. Load the SDK, exporter and instrumentors only
  when tracing is enabled, before changing the global provider. When upgrading,
  check both the missing-extra error and instrumentation of the installed SDKs:
  `uv run pytest tests/unit/fast_agent/test_context_otel.py` and
  `uv run --extra otel pytest tests/unit/fast_agent/test_context_otel.py`.

---

## `tiktoken` / `tokenizers` (privacy filter)

- **Offline source alignment (`src/fast_agent/privacy/tokenizer.py`)**: Hugging Face
  `tokenizers` 1.0.1 dropped the character offsets needed for redaction. We use
  the public `tiktoken.Encoding` API with the pinned OpenAI Privacy Filter
  `tokenizer.json`, not `get_encoding()` (which may download a vocabulary).
  `o200k_base` has too few special tokens and `o200k_harmony` has too many.
  - On a model revision change, verify the ByteLevel mapping, split regex, rank
    order, special IDs and lack of normalization, padding or injected tokens
    **before** updating `PRIVACY_FILTER_TOKENIZER_SHA256` in `model_resolver.py`.
    A byte round trip alone cannot establish that two models assign the same IDs.
  - Revisit migrating to native offsets when
    [tokenizers #2521](https://github.com/huggingface/tokenizers/issues/2521)
    ([proposed implementation](https://github.com/huggingface/tokenizers/pull/2792))
    ships, or if `tiktoken` provides equivalent source ranges. Only switch if it
    simplifies maintenance enough to justify any new dependency. Compare IDs,
    overlapping character ranges for split UTF-8, and real ONNX redactions
    offline, including at window boundaries.
  - Tests: run `uv run --python 3.14 --extra privacy pytest tests/unit/fast_agent/privacy/ tests/unit/fast_agent/session/test_trace_exporter.py`.

---

## `anyio`

- **MCP OAuth cancellation (`src/fast_agent/mcp/oauth_client.py`)**: keep
  `anyio<4.17` for now. On 4.17, native asyncio task cancellation waits for
  `to_thread.run_sync()` to finish. Outside Live this can delay cancellation
  for the full browser timeout or until someone pastes a callback URL.
  Before lifting the cap, give both workers a cooperative stop signal and
  join them on cancellation. Don't abandon a thread that can still read stdin.
  Run `tests/unit/fast_agent/mcp/test_oauth_live_callback.py` with the candidate.

---

## `httpx2` / `httpcore2` (provider and MCP clients)

- **Linux system trust selection (`src/fast_agent/net/tls_trust.py`)**
  - Mirrors HTTPCore2 2.18.4's compiled OpenSSL paths and distro bundle order.
    Keep `VERIFY_X509_STRICT` and `VERIFY_X509_PARTIAL_CHAIN` for Linux system
    stores and the certifi fallback on all supported Python versions. Upstream
    now sets both only on Python 3.13 and later.
    A lazy directory and an absent store both report zero
    eager roots; only the latter permits fast-agent's `auto` certifi fallback.
    Used for OpenAI-compatible Chat (including Azure), all Responses adapters,
    Anthropic (direct and Vertex), Copilot inference, remote MCP (including
    OAuth) and the DNS-pinned transport. Copilot and pinned requests must not
    inherit ambient CA overrides. Uses public SSL and client APIs, not private
    SDK imports or patches.
  - Azure and Anthropic clients use their SDK's `DefaultAsyncHttpxClient` with
    explicit trust and disable SDK retries. Fast-agent owns transient retries;
    certificate failures must not be retried by the SDK before classification.
    Cloud credential acquisition and server-side Hugging Face token verification
    remain separate from the model and MCP client transports.
  - On upgrade, compare upstream path selection and test lazy directories,
    environment overrides, HTTPS proxies and certificate rejection on HTTPS
    and WSS. Remove the mirror if the public API can distinguish missing
    defaults from lazy, restricted or broken stores without a handshake.
  - Tests: `test_tls_trust.py`, `test_chat_tls.py`.

---

## `openai`

- **Responses SSE cleanup (`src/fast_agent/llm/provider/openai/responses.py`)**
  - In SDK 3.77.0, both raw and accumulated async streams suppress transport
    errors on close when another exception is propagating. Let the SDK close
    normally before re-raising `RepetitionDetected`: fast-agent must not retry
    a rejected generation if closing it failed.
  - On upgrade, run `test_cleanup_failure_does_not_resend_rejected_stream`
    and `test_copilot_sse_early_exit_releases_buffered_events`. Closing only
    the underlying HTTP response leaves paused SDK readers alive.

- **Responses WebSocket TLS (`src/fast_agent/llm/provider/openai/responses_websocket.py`)**
  - The public `responses.connect(websocket_connection_options=...)` forwards
    `ssl` to `websockets.connect` even though the SDK's TypedDict omits it.
    On upgrade, verify that the provider SSL context still reaches the WSS dial
    (`test_responses_https_and_wss_share_verified_fallback` in `test_tls_trust.py`).

- **Private strict-schema helper (`src/fast_agent/llm/provider/openai/schema_sanitizer.py`)**
  - Imports `openai.lib._pydantic._ensure_strict_json_schema` (private, mutates
    in place; wrapped in `sanitize_response_format_schema` with `deepcopy`).
  - Check on upgrade: verify location/signature or migrate if OpenAI exposes a
    public strict-schema normalizer. Check `test_openai_schema_sanitizer.py`
    for required fields, typed mappings and disjoint tagged unions (`anyOf`
    since 3.75.0).
- **Private `_custom_headers` & `_enforce_credentials` (`src/fast_agent/llm/provider/openai/llm_openai.py`, `src/fast_agent/llm/provider/copilot/openai_client.py`)**
  - Mutates `client._custom_headers` after `AsyncOpenAI(...)` construction to
    isolate/strip ambient `OPENAI_CUSTOM_HEADERS` and `Authorization` headers;
    Copilot gateway client also passes `_enforce_credentials=False`.
  - `src/fast_agent/llm/provider/openai/client.py` overrides `_validate_headers` for explicit no-auth clients.
  - Check on upgrade: verify `AsyncOpenAI` still stores merged custom headers on
    `_custom_headers` and accepts `_enforce_credentials`, or switch to a public
    opt-out if added.
- **Official `api.openai.com` & Azure `assistant.reasoning_content` guard (`src/fast_agent/llm/provider/openai/llm_openai.py`, `src/fast_agent/llm/provider/openai/llm_azure.py`)**
  - Unknown models on OpenAI-compatible endpoints default to `"reasoning_content"`
    replay so multi-turn thinking models (vLLM, SGLang, llama.cpp, etc.) retain
    their reasoning history without requiring a `ModelDatabase` entry.
  - Official `api.openai.com` Chat Completions (no custom `base_url` or
    `api.openai.com`) and `AzureOpenAILLM` enforce strict message schemas that
    reject `assistant.reasoning_content` on unknown/unlisted models (e.g.,
    fine-tunes), so `_default_unknown_model_reasoning_mode()` returns `None` on
    those endpoints.
  - Check on upgrade: re-verify if official OpenAI Chat Completions accepts or
    ignores `assistant.reasoning_content` on unknown models.

---

## `anthropic` (and `DefaultAsyncHttpxClient` / `httpx`)

- **Proxy mounts & custom header isolation (`src/fast_agent/llm/provider/copilot/messages.py`)**
  - Calls `http_client._mounts.clear()` on `DefaultAsyncHttpxClient(trust_env=False)`
    and replaces `client._custom_headers = headers` on `AsyncAnthropic(...)`.
  - Why: the pinned Anthropic SDK still installs environment proxy mounts even
    when `trust_env=False`, and merges `ANTHROPIC_CUSTOM_HEADERS` during
    construction.
  - Rechecked with [2.24.0](https://github.com/anthropics/anthropic-sdk-python/releases/tag/v2.24.0)
    on 2026-12-21: `trust_env=False` now prevents proxy mounts, but ambient custom
    headers still merge. On upgrade remove `_mounts.clear()` and keep the header
    isolation test and override. Do not remove the mount workaround on 1.17.0.
  - The [2.x migration](https://platform.claude.com/docs/en/api/migration-2026-10-21)
    also changes API versions, authentication and legacy sampling behavior. Convert
    `BetaMessageParam(...)` constructors to role-specific dictionaries (now a union)
    and handle SDK `APITimeoutError` in stream tests before switching the pin.

---

## `mcp`

Upgrade `mcp[skills]` and `mcp-types` together.

- **Provisional Skills helpers (`src/fast_agent/mcp/skills_extension.py`, `src/fast_agent/skills/mcp_registry.py`, `src/fast_agent/skills/mcp_runtime.py`)**
  - SDK 2.4 supplies the request parameters, `Skill` validation and `verify_file`.
    Keep local single-page result models: the SDK coerces resource sizes, omits
    `result_type` and its high-level client merges pages before host checks.
    `SkillsClient.list_skills` keeps the first entry for duplicate URIs;
    fast-agent rejects ambiguous entries and keeps completed pages if a later
    fetch fails. `SkillsClient.read_file` accepts one match among other items;
    fast-agent requires exactly one item, pins active revisions and refreshes
    on manifest drift.
  - Check on upgrade: remove local models when strict sizes, complete results,
    cursor access and omitted vs. zero TTL survive decoding. Preserve catalog
    budgets, ambiguous-URI rejection and per-entry filtering. Recheck YAML 1.2
    handling against the local YAML 1.1 loader before dropping normalization.
    Only use `verify_file` for bulk companion reads if it stops rebuilding the
    full manifest index on each call.
  - Tests: `tests/integration/mcp_2026/test_sdk_skills.py`,
    `tests/unit/fast_agent/skills/test_mcp_registry.py` and
    `tests/unit/fast_agent/skills/test_mcp_runtime_verification.py`.

- **Client-only imports (`src/fast_agent/ui/live`, `src/fast_agent/mcp/client_connection.py`)**
  - SDK 2.4 loads `mcp.server` through both `mcp.__init__` and the client's
    in-memory transport. Keep UI data imports on `mcp_types` and defer SDK
    Skills imports until an actual connection or skill operation.
  - Check on upgrade: compare fresh processes for an idle Workbench mount and
    a real passthrough agent. If both upstream import paths become lazy, extend
    the no-server-import regression test to the initialized agent.
  - Tests: `tests/unit/fast_agent/ui/live/test_live_startup_imports.py` and
    `tests/unit/fast_agent/llm/test_provider_key_manager_hf.py`.

- **Interactive OAuth (`src/fast_agent/mcp/oauth_client.py`)**
  - Uses only the public `mcp.client.oauth` API. `_EndpointOAuthSteps` overrides
    `OAuthSteps.discover` to accept Protected Resource Metadata published at, or
    naming, a parent of the endpoint, and `OAuthSteps.get_client` to reject an
    unusable registration before login. `KeyringOAuthStore` keeps the SDK's
    `StoredTokens` JSON under the existing `oauth:tokens:<resource>` key.
  - `ServerSettings` keeps the fixed `redirect_path` that published client metadata
    documents list, and accepts servers that do not advertise PKCE support.
  - `FastAgentOAuth` imports credentials that versions using the deprecated
    `OAuthClientProvider` saved. A refresh token is kept only if its issuer and
    client were recorded and still match.
  - Check on upgrade: remove the `discover` override if the SDK accepts parent
    resources. Verify that `StoredTokens` still has a top-level `context`, and that
    older stored values still load. The credential import can be removed once
    upgrades from 0.11.2 and earlier no longer matter.
  - Tests: `tests/unit/fast_agent/mcp/test_oauth_provider_urls.py` and
    `tests/integration/mcp_2026/test_oauth_login.py`.

- **Intermediate stale markers (`src/fast_agent/mcp/client_connection.py`)**
  - The SDK's `Client.call_tool()` returns only the final result. The fast-agent
    subclass wraps `Client._drive_input_required` to retain a boolean stale
    marker from any input round until the tool finishes. The SDK still owns
    input dispatch, retries, limits and request state.
  - Check on upgrade: prefer native primitive tags and stale handling or a
    public per-round observer. Verify the driver and retry signatures, and
    remove `_PrimitiveTagWriter` in `client_gateway.py` once the SDK mirrors
    `Mcp-Primitive-Tag` itself.
  - Tests: `tests/integration/mcp_2026/test_catalog_request_budget.py` and
    `tests/unit/fast_agent/mcp/test_client_gateway.py`.

- **Streamable HTTP JSON-RPC reply diagnostics (`src/fast_agent/mcp/client_gateway.py`)**
  - The HTTPX response hook runs before the streamed body is read. Wrap the
    response's public `aread()` for JSON POST replies so diagnostics see the
    decoded bytes only when the MCP transport reads them. This distinguishes
    actual wire replies from SDK-generated errors without touching SSE streams.
    Match SDK 2.4's POST correlation: JSON-RPC errors use the request ID even
    for HTTP 200 with a null ID; successful results must still match by ID.
  - Check on upgrade: verify that Streamable HTTP still uses `Response.aread()`
    for JSON replies, or switch to a public wire-message observer if added.
  - Tests: `tests/unit/fast_agent/mcp/test_client_gateway.py`.

- **Events routing headers and caller-minted stream IDs (`src/fast_agent/mcp/client_connection.py`, `src/fast_agent/mcp/events_subscriptions.py`, `src/fast_agent/mcp/events_stream.py`)**
  - MCP 2.4.0 and 2.4.1 set `Mcp-Name` for custom methods, but `ClientSession._headers_for_params`
    only mirrors `x-mcp-header` arguments for `tools/call`. SEP-3415 also requires
    `Mcp-Param-*` on Streamable HTTP `events/poll` and `events/stream` requests.
    Cache the SDK's `x_mcp_header_map` with each server's event descriptors, not
    just on the connection that listed them. Refresh or discard the maps with
    discovery, including when an invalid event type is filtered out.
  - `ClientSession.send_request()` accepts `ClientMessageMetadata`, but only
    forwards its resumption hints, not `metadata.headers`. It cannot set a request ID.
    `MCPClientConnection._send_events_request()` uses `ClientSession._stamp()` and
    `ClientSession._dispatcher.send_raw_request()` with `CallOptions["headers"]`,
    encoding `Mcp-Name` and using `mcp_param_headers` on the serialized arguments.
    Annotated polls retain `Client.read_timeout_seconds`; unannotated polls stay on
    the public API.
  - Streams also need `CallOptions["request_id"]` to register the notification
    route before sending. The public `NotificationFilter` delivers notifications
    in wire order. Omit the read timeout because heartbeats govern stream liveness.
  - On request-scoped connections AnyIO can wrap a server `MCPError` on exit.
    `MCPClientConnection.__aexit__` preserves the original exception only when
    it is the sole leaf, so `HeaderMismatch` can trigger one re-list and retry
    without hiding teardown failures.
  - Check on upgrade: prefer public Events or per-request header APIs. Remove
    manual mirroring when the SDK handles both methods, including when discovery
    ran on a different connection. Keep the raw stream path until the SDK also
    supports pre-registering the route. Until then verify `_stamp`,
    `_dispatcher.send_raw_request`, and both `CallOptions` fields.
  - Tests: `tests/unit/fast_agent/mcp/test_client_connection.py`,
    `tests/unit/fast_agent/mcp/test_mcp_aggregator_events.py`,
    `tests/unit/fast_agent/mcp/test_events_stream.py`,
    `tests/unit/fast_agent/mcp/test_events_subscriptions.py`,
    `tests/integration/mcp_2026/test_modern_events.py`.

- **Forced-modern client entry (`src/fast_agent/mcp/client_connection.py`)**
  - `_ForcedModernClient.__aenter__()` reads/sets `Client._entered`, calls
    `Client._build_session(exit_stack)`, and assigns `Client._session` and
    `Client._exit_stack` so `protocol_mode="modern"` performs a single
    `discover` handshake without legacy fallback.
  - Check on upgrade: verify `Client._entered`, `Client._build_session`,
    `Client._session`, and `Client._exit_stack`, or migrate if `Client` exposes
    a public strict-modern mode. Before adding extensions with lifespan hooks,
    compare the SDK's `_start_extensions()` and per-request error handling
    with this custom entry path; selecting a fixed version skips discovery.
- **Server session connection & cleanup hooks (`src/fast_agent/mcp/server/harness_adapter.py`)**
  - `harness_adapter.py` reads `call._ctx.request_context.session._connection`
    for per-connection server session identity and pushes cleanup callbacks onto
    `connection.exit_stack`.
  - Check on upgrade: verify `ServerSession._connection` and its `exit_stack`
    or switch to public server-session lifecycle hooks when added.

- **Hydrated tool listing seeding (`src/fast_agent/mcp/client_connection.py`)**
  - `MCPClientConnection.seed_tool_listing()` calls the private
    `ClientSession._absorb_tool_listing(ListToolsResult(tools=...), complete=...)`
    helper when hydrating tagged tool definitions from disk without issuing a wire
    `tools/list` RPC.
  - Why: `ClientSession.call_tool()` validates structured outputs against
    `_tool_output_schemas` and mirrors `x-mcp-header` parameters via
    `_x_mcp_header_maps`; without seeding those maps, the first hydrated
    `tools/call` would trigger a hidden `tools/list` or miss `Mcp-Param-*` headers.
  - Check on upgrade: verify `ClientSession._absorb_tool_listing` signature and
    behavior, or migrate to a public session seeding API if `mcp` adds one.
  - Tests: `tests/integration/mcp_2026/test_catalog_request_budget.py` checks
    both header mirroring and output validation on a fresh client without an
    extra listing. Disk-cache edge cases: `tests/unit/fast_agent/mcp/test_definition_cache_store.py`.

---

## `agent-client-protocol` (`acp`)

- **Native journal stdio (`src/fast_agent/acp/server/journal.py`)**
  - The Windows SDK writer consults `sys.stdout` on each send, unlike the POSIX
    writer which duplicates the pipe at startup. The journal reserves a protocol
    descriptor before redirecting diagnostics, then supplies an explicit writer
    and the public `stdio_streams()` reader to `run_agent` on Windows.
  - Recheck whether both platforms pin stdout at startup on upgrade. Verify real
    pipes and EOF with `tests/integration/history-architecture/test_windows_journal_acp.py`.

- **`field_meta` attribute for wire `_meta` (`src/fast_agent/acp/tool_progress.py`, `src/fast_agent/acp/tool_permissions.py`)**
  - Relies on the ACP Python SDK's `field_meta` attribute name for nested tool
    updates and the tool call in a permission request.
  - Check on upgrade: verify `field_meta` naming/aliasing on ACP schema models,
    including `_meta.parentToolCallId` in `tests/unit/acp/test_tool_progress.py`.
- **Removed private `ToolCallTracker._calls` access (`src/fast_agent/acp/tool_progress.py`)**
  - `cleanup_session_tools()` previously inspected `ToolCallTracker._calls`; it
    now forgets locally tracked external IDs via the public `tracker.forget()`
    method.
- **Terminal RPC cleanup (`src/fast_agent/acp/terminal_runtime.py`)**
  - The terminal runtime uses `AgentSideConnection._conn.send_request()` for
    raw terminal RPCs. Kill and release have independent deadlines. On upgrade,
    verify a cancelled request does not prevent the next request on the same
    connection, and recheck whether the public terminal methods can replace
    raw requests while preserving response handling.
  - Run `uv run pytest tests/unit/acp/test_terminal_runtime.py tests/integration/acp/test_acp_terminal.py`.

---

## `pydantic-monty`

Monty 1.8.0b4 includes checker stubs for `map`, `os.walk` and `os.scandir`.
These no longer need a retry or a hint exception. On upgrades, verify `map`
in `test_ptc_runtime.py` and directory iteration with checking on and off
across file-access modes in `test_ptc_files.py`.

- **Generator suspension (`src/fast_agent/ptc/runtime.py`)**
  - Monty 1.8.0b4 supports lazy generators and native `next()`, but
    [starred unpacking cannot suspend for host calls](https://github.com/pydantic/monty/blob/87776badcbdee75d8c053d4f51461750a510a8c2/docs/limitations/generators.md#L17-L25).
    Both generator expressions and `yield` functions can hit this error. Suggest
    `gather(*[...])` or `gather(*list(gen()))` for independent calls and a loop
    for OS operations in synchronous consumers like `any`. Never replay: earlier
    calls may have completed. `next(list)` is intentionally rejected as in CPython.
  - Check on upgrade: when upstream's `test_llm_gather_fan_out` passes,
    retire the tool hint and require successful dispatch in both checker modes
    in `test_ptc_runtime.py::test_gather_generator_hint_preserves_prior_calls`.
    Check `any` and `join` over `Path` reads independently before removing
    the OS hint (see `test_ptc_files.py::test_generator_file_access_suggests_a_loop`).

- **`PurePosixPath` return from `path_resolve()` / `path_absolute()` (`src/fast_agent/ptc/files.py`)**
  - `SandboxFilesystem.path_resolve()` and `path_absolute()` return
    `PurePosixPath` (typed `-> Any` over `AbstractOS`'s `-> str` annotation)
    rather than `str`.
  - Why: in `pydantic-monty 1.8.0b4`, returning `str` from `path_resolve` /
    `path_absolute` hands a Python `str` back to sandbox code instead of a
    `PosixPath`, breaking `Path(...).resolve().exists()`.
  - Check on upgrade: check whether Monty wraps `str` returns from
    `path_resolve` / `path_absolute` into `PosixPath` (or updates
    `AbstractOS`'s return annotation to `PurePosixPath`); simplify when aligned.
  - Tests: `tests/unit/fast_agent/ptc/test_ptc_files.py`.

- **Read-only `HOME` passthrough for `os.path.expanduser("~")` (`src/fast_agent/ptc/files.py`)**
  - With `read=True`, `SandboxFilesystem` sets `HOME` to `Path.home().as_posix()`
    for both `os.getenv()` and `os.environ`, overriding any supplied value.
    Other environment access remains subject to the configured allowlist.
  - Why: `pydantic-monty 1.8.0b4` implements `os.path.expanduser("~")` via
    `os.getenv("HOME")` and lacks `Path.home()`.
  - Check on upgrade: if Monty adds a dedicated home-dir OS callback or
    `Path.home()` support, switch to that and remove the `os.getenv("HOME")`
    special case.
  - Tests: `tests/unit/fast_agent/ptc/test_ptc_files.py`.

- **Explicit reload of a stored definition (`src/fast_agent/ptc/stored_exec.py`, `runtime.py`, `store.py`)**
  - Monty 1.8.0b4 can run `exec(await load("k"))`, but its checker cannot see
    the function name introduced by the string. On an `unresolved-reference`
    for that name, a leading, literal, single-definition pattern can use two
    checked feeds in the same session. The first installs the declaration
    without host callbacks. The second retains the real store/load and checks
    the caller but removes the `exec` token. Never run loaded text on top of
    a stub, skip checks on these feeds or replay a runtime failure.
  - Check on upgrade: an initial `MontyTypingError` must run no statements,
    leave the session usable, and allow subsequent feeds to check both the
    body and calls against current stubs. Recheck concise diagnostics and
    nested call counts in `tests/unit/fast_agent/ptc/test_ptc_stored_exec.py`.
    Also recheck CRLF inside triple quotes: CPython normalizes literal line
    breaks but Monty keeps them, so we use the verbatim source when unambiguous.
    Retire the recovery if upstream handles these literal definitions natively.

- **Partial union attributes (`src/fast_agent/ptc/runtime.py`)**
  - Monty 1.8.0b4 splits `unresolved-attribute` into `missing-attribute`
    and `missing-union-attribute`. Only the latter can qualify for the
    existing pre-execution retry. For example, `re.search(...).group(1)`
    can work even though a regex match is optional. A real miss can fail
    after a tool has run. Never replay a runtime error.
  - Check on upgrade: verify concise diagnostic headers, both sides of
    wrapped results, mixed errors, and exact dispatch counts on hits and
    misses in `tests/unit/fast_agent/ptc/test_ptc_diagnostics.py`.

- **Argument checking before dispatch (`src/fast_agent/ptc/runtime.py`)**
  - Monty can report an unpacked value against an omitted parameter or widen
    a valid enum to `str`. `_only_false_positives()` permits a retry for
    ambiguous named mappings, but rejects concrete `None` and literal
    mismatches in inline `**{...}` calls. The host AST identifies explicit
    keys only; it never evaluates values. Ignore quoted contents such as
    `"Any"` when deciding whether to retry, not when reporting errors.
  - Check on upgrade: compare valid `**kwargs` with omitted parameters and
    nested objects against invalid literal arguments. Remove the unpacking
    exception when upstream reliably distinguishes them. The checker is
    not a substitute for validating inputs at the tool boundary.
  - For explicitly typed `additionalProperties`, the canonical checker stub
    narrows `**kwargs` only for scalar types without aliases or patterns.
    Monty treats raw aliases as extras and can reject valid computed records
    or `list[int]` values for `list[float]`. The model can still see the shape.
    Recheck these examples before narrowing more types.
  - Tests: `tests/unit/fast_agent/ptc/test_ptc_runtime.py`,
    `tests/unit/fast_agent/ptc/test_ptc_argument_contract.py`.

- **Targeted Monty gap hints (`src/fast_agent/ptc/runtime.py`)**
  - `_direct_io_hint()`, `_sandbox_gap_hint()` and `_syntax_error_result()`
    match `pydantic-monty 1.8.0b4` diagnostics for:
    - `Path.home()`, `Path.expanduser()`, `open(..., "x")` exclusive creation, unknown
      encodings and `Source is too deeply nested`;
    - `subprocess`, `os.system()` and unavailable modules such as `shutil` and `struct`;
    - `async with`, `async for`, `except*`, `asyncio.Semaphore`,
      subclassing built-ins other than `object` and `type`, and
      `gather(..., return_exceptions=True)`.
      The latter is now an `unknown-argument` error before execution in
      checked mode, but a runtime error with checking off.
  - Check on upgrade: re-run the real-Monty hint tests and remove or narrow
    individual matchers as upstream Monty adds support for those constructs or
    changes its error wording. If exclusive creation becomes available, also
    remove the create-if-absent guidance in `src/fast_agent/ptc/prompt.py`.
  - Tests: `tests/unit/fast_agent/ptc/test_ptc_files.py`,
    `tests/unit/fast_agent/ptc/test_ptc_runtime.py`.

---

## Scheduled removals

- **Legacy history shorthand aliases `/save`, `/save_history`, `/load`, `/load_history` — remove in `0.11.0`**
  - **What**: Deprecated top-level aliases duplicating `/history save` and `/history load` (superseded by sessions). Dropped from completion and help/discovery listings; kept working through `0.10.x` with a one-line warning.
  - **Where in code**:
    - `src/fast_agent/ui/prompt/parser.py`: `_SLASH_ALIAS_PARSERS` entries (`"save"`, `"save_history"`, `"load"`, `"load_history"`), `_parse_save_history_alias()`, `_parse_load_history_alias()`, `_DEPRECATED_HISTORY_ALIAS_REPLACEMENTS`, and `deprecated_history_alias_notice()`.
    - `src/fast_agent/ui/live/command_io.py`: deprecation notice emission in `dispatch_live_slash_command()`.
  - **Notice**: `"/<alias> is deprecated and will be removed in 0.11.0 — use /history save|load or sessions"`.
  - **Removal plan**: Delete the four alias entries, their parser helpers, and the deprecation notice plumbing for good in `0.11.0` (keep `/resume`, `/rename`, and `/fast`).
