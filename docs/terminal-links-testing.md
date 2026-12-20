# Terminal link regression checks

Fast Agent publishes an OSC 8 destination with the visible label. Only the viewer
decides whether and where to open it. A terminal click is not an approval or a
command to launch a process on the agent host.

Use a disposable terminal, synthetic targets and no resumed conversation. Run
from the repo root after syncing the development environment. Never save live
authorization URLs, device codes, pasted redirects or raw terminal recordings in
test reports. OSC 8 metadata can contain the full URL even when only a host is visible.

## Automated flows

```bash
uv run --no-sync pytest -q tests/unit/fast_agent/ui/live/{test_transcript_links_pty,test_phase4_producers_and_chrome,test_live_images_markdown_and_plugins,test_stream_renderer}.py
uv run --no-sync pytest -q tests/unit/fast_agent/ui/live/{test_phase3_host_parity,test_phase3_elicitation_and_oauth,test_discovery_sheet,test_mobile_consent,test_mobile_elicitation}.py
uv run --no-sync pytest -q tests/unit/fast_agent/mcp/{test_mcp_connection_manager,test_elicitation_handlers,test_oauth_provider_urls}.py
uv run --no-sync pytest -q tests/integration/api/test_mcp_oauth_auto_escalation.py tests/integration/elicitation/test_url_elicitation_required_error.py
uv run --no-sync pytest -q tests/unit/fast_agent/commands/test_auth_command.py tests/unit/fast_agent/llm/providers/test_{codex,xai}_oauth.py tests/unit/llm/test_copilot_oauth.py
```

- **Linux PTY:** the standalone `test_transcript_links_pty.py` uses a real
  workbench, a private terminal, a synthetic draft and an independent event pipe.
  A rendered link hit must reach the app without a browser request. The first
  wheel, multiline paste and selection drag must work, with only one deliberate
  submission and clean terminal teardown. Other platforms skip this test.
- **Rendering:** inspect the actual emitted OSC 8 target, not just underlining or
  visible text. Test a differently labelled link, sources, local artifacts and
  invalid targets. Repeat with `NO_COLOR=1`; links should survive without colour.
- **Consent:** in fullscreen and scrollback, with a picker underneath, send the
  old Ctrl+O shortcut, then Ctrl+Y. The prompt must remain open and copy only the
  requested URL. Press Enter to review, then Enter to accept. On mobile tap
  Review followed by Accept; tapping the old Review position must not accept.
  Repeat with decline and cancel. On compact layouts, tapping Copy must not
  approve. An unsupported scheme must not become an actionable authorization link.
- **OAuth:** follow the synthetic terminal link, copy it explicitly, paste a
  synthetic redirect and submit. Check denial, invalid redirects, cancellation
  and clipboard failure. No auth URL should be saved to a fallback file or
  included in diagnostics. In Discovery, a wrong-port or premature callback
  must not reach the filter or even a fake registry search.
- **Device codes:** the provider tests use fake responses. Check successful
  polling, expiry and denial. No automatic browser launch on failure. MCP
  redirect handling is separate from provider device login.

## Viewer smoke test

Run this offline fixture in a standalone terminal and in a disposable Herdr pane.
It does not create an agent, register tools or use a model. The optional native
link gesture below opens the public example page in the viewer.

```bash
uv run --no-sync python -c '
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.workbench_app import WorkbenchApp

class Probe(WorkbenchApp):
    def _submit_text_direct(self, raw_text):
        self.set_toast(f"Intercepted submit: {len(raw_text)} characters")

store = SessionActivityStore()
reducer = ActivityReducer(store)
for i in range(16):
    reducer.begin_turn(f"Scroll control {i}")
    reducer.finalize_prose("[Example page](https://example.org/)")
    reducer.end_turn()
Probe(store=store, reducer=reducer).run()
'
```

1. Confirm the transcript scrolls. Type an unsent draft, move the caret and
   select part of the draft. Click the link normally. No host browser should
   start, no submit toast should appear, and the draft and selection should remain.
2. With the draft still present, use the viewer's native link action. In Herdr
   desktop use Ctrl-click (Cmd-click on macOS). Verify **one** page opens on the
   viewing device, not the remote shell host. With a touch client, record its
   supported gesture or lack of one; a plain tap must not launch a host browser.
3. Return to the pane without resizing. Verify first wheel in both directions,
   drag selection, typing and bracketed paste. Make one deliberate submission;
   only that submission should produce the toast. Repeat after resize and
   detach/reattach. Exit with Ctrl+C twice and check shell echo and scrolling.
4. Record viewer/version, host OS, gesture, link delivery and pass/fail for each
   interaction. Treat viewer-only behavior as a separate check: a PTY can verify
   what Fast Agent emitted and received, not that an external browser opened.

## Discovery and authorization in a viewer

Use a disposable test catalog with a service endpoint distinct from its card URL,
a document, and a registry search endpoint. Use a test provider or the offline
tests above, never a production account.

1. In `/discover`, select each item. Compare the terminal link destination to
   **Ctrl+Y** on a wide screen and the compact Copy action at phone width. For
   the service they must both target the endpoint, not the card. Enter retains
   its normal inspect/preview action.
2. Start an OAuth connection. Verify the authorization host is visible but its
   query is not ordinary sheet text. Follow the link on the client or explicitly
   copy it. If the browser cannot reach the agent's listener, paste the redirect
   only when the sheet requests it. A wrong port must not change the search
   field. A matching redirect should reach only the waiting listener.
3. Repeat and cancel with Esc. Verify focus and scrolling return, no turn was
   sent, and no stale authorization link remains. A terminal without link
   gestures should still permit explicit copy if its clipboard supports it.
