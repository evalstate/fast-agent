"""Live bottom sheet for OAuth callback and device authorization."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Literal
from urllib.parse import parse_qs, urlparse

from rich.text import Text

from fast_agent.mcp.oauth_callback_parse import (
    callback_uri_matches_expected,
    extract_oauth_callback_params,
    parse_safe_http_url,
)
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    InteractiveSheet,
    KeyEvent,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetStep,
    TextEvent,
    apply_single_line_edit_key,
    compact_viewport,
    terminal_url_link,
)
from fast_agent.ui.live.styles import make_link_style, resolve_glyph_set
from fast_agent.ui.sheet_hints import SheetHint, action_hint, enter_hint, esc_hint

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest


class OAuthCallbackSheet(InteractiveSheet[str | None]):
    """Collect a redirect URL or display a device code while the caller polls."""

    def __init__(
        self,
        request: OAuthCallbackPromptRequest,
        *,
        copy_fn: Callable[[str], bool | None] | None = None,
        show_url_fn: Callable[[str], object] | None = None,
    ) -> None:
        self.request = request
        self._authorization = parse_safe_http_url(request.authorization_url)
        self._manual = parse_safe_http_url(request.device_verification_uri)
        redirect = parse_safe_http_url(request.redirect_uri)
        self._expected_display = redirect.url.split("?", 1)[0].split("#", 1)[0] if redirect else ""
        self._copy_fn = copy_fn
        # Never send a device link containing a user code to the transcript on copy failure.
        self._show_url_fn = None if request.device_user_code else show_url_fn
        self._value = ""
        self._caret = 0
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._pending_mismatch_url: str | None = None
        self._compact = False
        self._cols = 80

    def set_viewport(self, cols: int, rows: int) -> None:
        self._compact = compact_viewport(cols, rows)
        self._cols = cols

    def _default_info_status(self) -> str:
        if self._authorization is not None and self.request.awaiting_browser:
            return (
                "Authorize in your browser. If it can't reach fast-agent, paste the callback URL."
            )
        if self._authorization is not None:
            return "Open the link, authorize, then paste the callback URL."
        if self.request.authorization_url:
            return "No valid authorization link. Paste the callback URL."
        return "Paste the callback URL from your browser."

    def _device_frame(self, code: str) -> SheetFrame:
        prefilled = self._authorization is not None and self._authorization != self._manual
        instructions = Text("Check code: " if prefilled else "Enter code: ").append(
            code, style="bold"
        )
        if self._manual is not None:
            # Keep the full address readable for approval on a second device.
            url = self._manual.url
            label = f"{resolve_glyph_set().ext_link} {url}"
            if len(label) > self._cols - 3:
                label = url
            elif len(label + " · Enter code manually") <= self._cols - 3:
                label += " · Enter code manually"
            instructions.append("\n").append(label, style=make_link_style(url))
        lines = _wrap_cell_text(instructions, max(1, self._cols - 3))

        link = None
        hints = []
        if self._authorization is not None:
            if prefilled:
                label = "Open link" if self._compact else "Open approval link"
                link = terminal_url_link(self._authorization, label)
            hints.append(action_hint("ctrl+y", "Copy link" if self._compact else "copy link"))
        hints.append(action_hint("ctrl+k", "Copy code" if self._compact else "copy code"))
        hints.append(esc_hint("cancel"))
        return SheetFrame(
            title=f"authorize {self.request.server_name}",
            summary="oauth · waiting for approval",
            cursor=-1,
            link_line=link,
            detail=SheetDetail(lines=lines),
            empty_message="",
            status=self._status
            or (
                ""
                if self._compact
                else "Approve only if the code matches. This request resumes automatically."
            ),
            status_kind=self._status_kind,
            hints=tuple(hints),
            compact_controls=self._compact,
        )

    def frame(self) -> SheetFrame:
        if self.request.device_user_code:
            return self._device_frame(self.request.device_user_code)

        hints: list[SheetHint] = [enter_hint("submit")]
        if self._authorization is not None:
            hints.append(action_hint("ctrl+y", "copy link"))
        hints.extend([action_hint("ctrl+u", "clear"), esc_hint("cancel")])

        placeholder = "paste callback URL"
        if self.request.awaiting_browser:
            placeholder = "Only if needed: paste callback URL"
        if self._expected_display:
            placeholder += f" ({self._expected_display}…)"
        status = self._status or self._default_info_status()
        status_kind: Literal["info", "warning", "error"] = (
            self._status_kind if self._status else "info"
        )

        compact_actions: list[SheetHint] = []
        if self._compact:
            hints = [esc_hint("cancel"), action_hint("ctrl+u", "Clear"), enter_hint("Submit")]
            if self._authorization is not None:
                compact_actions.append(action_hint("ctrl+y", "Copy link"))
            if self._pending_mismatch_url is not None:
                status = "Callback URL mismatch."
                if self._expected_display:
                    status += f"\nExpected: {self._expected_display}"
                # Move confirmation away from Submit so tapping twice in the
                # same place can't accidentally accept a mismatched callback.
                hints = [esc_hint("cancel"), enter_hint("Use anyway"), SheetHint("", "Mismatch")]
                compact_actions.append(action_hint("ctrl+u", "Clear"))

        # Keep the destination editable and visible, but never echo the code or state.
        destination = self._value.split("?", 1)[0].split("#", 1)[0]
        display = destination + "•" * (len(self._value) - len(destination))
        return SheetFrame(
            title=f"authorize {self.request.server_name}",
            summary="oauth · "
            + ("waiting for browser" if self.request.awaiting_browser else "paste callback URL"),
            cursor=-1,
            input_value=(display, self._caret),
            input_placeholder=placeholder,
            link_line=(
                terminal_url_link(self._authorization, "Open sign-in link")
                if self._authorization
                else None
            ),
            status=status,
            status_kind=status_kind,
            hints=tuple(hints),
            compact_controls=self._compact,
            compact_actions=tuple(compact_actions),
            min_rows=5 + (2 if self._authorization else 0),
        )

    def _clear_feedback(self) -> None:
        self._status = ""
        self._status_kind = "info"
        self._pending_mismatch_url = None

    def _copy(self, text: str) -> bool:
        if self._copy_fn is not None:
            with suppress(Exception):
                return self._copy_fn(text) is not False
        return False

    def _copy_auth_url(self) -> SheetStep[str | None]:
        if self._authorization is None:
            self._status = "No valid authorization link."
            self._status_kind = "error"
            return SheetStep()
        if self._copy(self._authorization.url):
            self._status = "copied URL"
            self._status_kind = "info"
        else:
            # The link may not be clickable either, so show the URL itself. The
            # sheet truncates long text; the transcript wraps it in full.
            if self._show_url_fn is not None:
                self._show_url_fn(self._authorization.url)
                self._status = "Couldn't copy. The full URL is shown above."
            else:
                self._status = (
                    "Use the code and address above." if self._manual else "Couldn't copy the URL."
                )
            self._status_kind = "warning"
        return SheetStep()

    def _submit(self) -> SheetStep[str | None]:
        candidate = self._value.strip()
        if not candidate:
            self._status = "Paste the full callback URL."
            self._status_kind = "error"
            self._pending_mismatch_url = None
            return SheetStep()

        if parse_safe_http_url(candidate) is None:
            self._status = "Invalid callback URL. Paste the full HTTP(S) callback URL."
            self._status_kind = "error"
            self._pending_mismatch_url = None
            return SheetStep()

        try:
            extract_oauth_callback_params(candidate)
        except RuntimeError:
            if parse_qs(urlparse(candidate).query).get("error"):
                self._status = "Authorization denied. Open the authorization link to retry."
            else:
                self._status = "Callback URL missing authorization code."
            self._status_kind = "error"
            self._pending_mismatch_url = None
            return SheetStep()

        if (
            self.request.redirect_uri
            and not callback_uri_matches_expected(candidate, self.request.redirect_uri)
            and self._pending_mismatch_url != candidate
        ):
            self._pending_mismatch_url = candidate
            expected = f"Expected {self._expected_display}" if self._expected_display else ""
            self._status = (
                "Callback URL mismatch. "
                f"{expected + ' — ' if expected else ''}press enter again to use it anyway."
            )
            self._status_kind = "warning"
            return SheetStep()

        return SheetStep(done=True, result=candidate)

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        k = event.name if isinstance(event, KeyEvent) else None
        if k in ("escape", "ctrl_c") or (k == "ctrl_d" and not self._value):
            return SheetStep(done=True, result=None)
        if k == "ctrl_y":
            return self._copy_auth_url()
        if self.request.device_user_code:
            if k == "ctrl_k":
                copied = self._copy(self.request.device_user_code)
                self._status = "Copied code." if copied else "Couldn't copy. Select the code above."
                self._status_kind = "info" if copied else "warning"
            return SheetStep()

        if isinstance(event, (TextEvent, PasteEvent)):
            chunk = event.text.replace("\r", "").replace("\n", "")
            if chunk:
                self._value = self._value[: self._caret] + chunk + self._value[self._caret :]
                self._caret += len(chunk)
                self._clear_feedback()
            return SheetStep()

        if k is not None:
            if k == "enter":
                return self._submit()
            edited = apply_single_line_edit_key(
                self._value, self._caret, k, clear_all_at_zero_ctrl_u=True
            )
            if edited is not None:
                self._value, self._caret, mutated = edited
                if mutated:
                    self._clear_feedback()
        return SheetStep()


__all__ = ["OAuthCallbackSheet"]
