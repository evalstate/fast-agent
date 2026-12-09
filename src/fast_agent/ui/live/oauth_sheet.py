"""Deadlock-free live bottom sheet for pasting OAuth callback URLs."""

from __future__ import annotations

import webbrowser
from typing import TYPE_CHECKING, Literal
from urllib.parse import parse_qs, urlparse

from rich.text import Text

from fast_agent.mcp.oauth_callback_parse import (
    callback_uri_matches_expected,
    extract_oauth_callback_params,
    parse_safe_http_url,
)
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    InteractiveSheet,
    KeyEvent,
    PasteEvent,
    SheetStep,
    TextEvent,
)
from fast_agent.ui.live.styles import make_link_style, resolve_glyph_set, resolve_style
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest


def _extract_oauth_error_detail(candidate: str) -> str | None:
    try:
        parsed = urlparse(candidate.strip())
    except ValueError:
        return None
    params = parse_qs(parsed.query)
    oauth_error = params.get("error", [None])[0]
    if not oauth_error:
        return None
    desc = params.get("error_description", [None])[0]
    return f"{oauth_error}: {desc}" if desc else oauth_error


class OAuthCallbackSheet(InteractiveSheet[str | None]):
    """Interactive sheet for pasting an OAuth redirect callback URL without touching raw stdin."""

    def __init__(
        self,
        request: OAuthCallbackPromptRequest,
        *,
        open_url_fn: Callable[[str], object] | None = None,
        copy_fn: Callable[[str], bool | None] | None = None,
    ) -> None:
        self.request = request
        self._open_url_fn = open_url_fn
        self._copy_fn = copy_fn
        self._value = ""
        self._caret = 0
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._opened_browser = False
        self._pending_mismatch_url: str | None = None

    def _default_info_status(self) -> str:
        if self.request.authorization_url:
            if self.request.reason:
                return f"{self.request.reason} · 1 Ctrl+O open · 2 approve · 3 paste URL"
            return "1 Ctrl+O open · 2 approve · 3 paste redirect URL"
        if self.request.reason:
            return f"{self.request.reason} · paste redirect URL"
        return "Paste the redirect URL from your browser"

    def frame(self) -> SheetFrame:
        title = f"authorize {self.request.server_name}"
        summary = "oauth · paste callback URL"
        rows: list[SheetRow] = []

        if self.request.reason:
            rows.append(
                SheetRow(
                    key="reason",
                    label=self.request.reason,
                    dim=True,
                )
            )

        safe_auth = parse_safe_http_url(self.request.authorization_url)
        auth_host_meta = safe_auth.display_host if safe_auth else ""
        if self.request.authorization_url:
            rows.append(
                SheetRow(
                    key="step1",
                    label="1  open the authorization link",
                    meta=auth_host_meta or self.request.authorization_url,
                    marked=self._opened_browser,
                )
            )
            rows.append(
                SheetRow(
                    key="step2",
                    label="2  approve access in your browser",
                    marked=self._opened_browser,
                )
            )
            step_num = "3"
        else:
            step_num = "1"

        rows.append(
            SheetRow(
                key="step3",
                label=f"{step_num}  paste redirect URL",
                meta=f"starts with {self.request.redirect_uri}",
                marked=bool(self._value.strip()),
            )
        )

        preview: list[Text] = []
        if self.request.authorization_url:
            g = resolve_glyph_set()
            url_line = Text()
            url_line.append(f"{g.ext_link} ", style=resolve_style("role.user"))
            if safe_auth is not None:
                url_line.append(safe_auth.display_host, style=resolve_style("strong"))
                url_line.append("  ")
                url_line.append(safe_auth.url, style=make_link_style(safe_auth.url))
            else:
                url_line.append(self.request.authorization_url, style=resolve_style("muted"))
            preview.append(url_line)

        hint_parts = ["⏎ submit"]
        if self.request.authorization_url:
            hint_parts.extend(["ctrl+o open link", "ctrl+y copy link"])
        hint_parts.extend(["ctrl+u clear", "esc cancel"])

        placeholder = (
            f"paste callback URL ({self.request.redirect_uri}…)"
            if self.request.redirect_uri
            else "paste callback URL"
        )
        status = self._status or self._default_info_status()
        status_kind: Literal["info", "warning", "error"] = (
            self._status_kind if self._status else "info"
        )

        return SheetFrame(
            title=title,
            summary=summary,
            rows=rows,
            cursor=-1,
            input_value=(self._value, self._caret),
            input_placeholder=placeholder,
            preview=preview,
            status=status,
            status_kind=status_kind,
            hints=" · ".join(hint_parts),
            preview_share=0.45,
        )

    def _clear_feedback(self) -> None:
        self._status = ""
        self._status_kind = "info"
        self._pending_mismatch_url = None

    def _open_auth_url(self) -> SheetStep[str | None]:
        if not self.request.authorization_url:
            self._status = "No authorization URL available."
            self._status_kind = "error"
            return SheetStep()
        safe_auth = parse_safe_http_url(self.request.authorization_url)
        if safe_auth is None:
            self._status = "Blocked URL: only http:// and https:// links can be opened."
            self._status_kind = "error"
            return SheetStep()
        try:
            opener = self._open_url_fn or webbrowser.open
            opened = bool(opener(safe_auth.url))
            if not opened:
                self._status = "Could not open browser — press Ctrl+Y to copy link"
                self._status_kind = "warning"
                return SheetStep()
            self._opened_browser = True
            self._status = "opened in browser"
            self._status_kind = "info"
        except Exception as exc:
            self._status = f"Failed to open URL: {exc}"
            self._status_kind = "error"
        return SheetStep()

    def _copy_auth_url(self) -> SheetStep[str | None]:
        if not self.request.authorization_url:
            self._status = "No authorization URL available."
            self._status_kind = "error"
            return SheetStep()
        if self._copy_fn is None:
            self._status = "Clipboard copy is unavailable."
            self._status_kind = "warning"
            return SheetStep()
        try:
            res = self._copy_fn(self.request.authorization_url)
            if res is False:
                self._status = "Failed to copy URL."
                self._status_kind = "error"
            else:
                self._status = "copied URL"
                self._status_kind = "info"
        except Exception as exc:
            self._status = f"Failed to copy URL: {exc}"
            self._status_kind = "error"
        return SheetStep()

    def _submit(self) -> SheetStep[str | None]:
        candidate = self._value.strip()
        if not candidate:
            if self.request.redirect_uri:
                self._status = (
                    f"Expected URL starting with {self.request.redirect_uri} — "
                    "paste the full redirect URL"
                )
            else:
                self._status = "Paste the full redirect URL"
            self._status_kind = "error"
            self._pending_mismatch_url = None
            return SheetStep()

        try:
            extract_oauth_callback_params(candidate)
        except RuntimeError as exc:
            err_detail = _extract_oauth_error_detail(candidate)
            if err_detail is not None:
                self._status = f"Authorization denied ({err_detail}) · press Ctrl+O to retry"
            elif self.request.redirect_uri:
                self._status = f"Expected URL starting with {self.request.redirect_uri} ({exc})"
            else:
                self._status = str(exc)
            self._status_kind = "error"
            self._pending_mismatch_url = None
            return SheetStep()

        if (
            self.request.redirect_uri
            and not callback_uri_matches_expected(candidate, self.request.redirect_uri)
            and self._pending_mismatch_url != candidate
        ):
            self._pending_mismatch_url = candidate
            self._status = (
                f"Expected URL starting with {self.request.redirect_uri} — "
                "press Enter again to use it anyway"
            )
            self._status_kind = "warning"
            return SheetStep()

        return SheetStep(done=True, result=candidate)

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        if isinstance(event, (TextEvent, PasteEvent)):
            chunk = event.text.replace("\r", "").replace("\n", "")
            if chunk:
                self._value = self._value[: self._caret] + chunk + self._value[self._caret :]
                self._caret += len(chunk)
                self._clear_feedback()
            return SheetStep()

        if isinstance(event, KeyEvent):
            k = event.name
            if k in ("escape", "ctrl_c"):
                return SheetStep(done=True, result=None)
            if k == "enter":
                return self._submit()
            if k == "ctrl_o":
                return self._open_auth_url()
            if k == "ctrl_y":
                return self._copy_auth_url()
            if k == "left":
                self._caret = max(0, self._caret - 1)
                return SheetStep()
            if k == "right":
                self._caret = min(len(self._value), self._caret + 1)
                return SheetStep()
            if k in ("home", "ctrl_a"):
                self._caret = 0
                return SheetStep()
            if k in ("end", "ctrl_e"):
                self._caret = len(self._value)
                return SheetStep()
            if k == "backspace":
                if self._caret > 0:
                    self._value = self._value[: self._caret - 1] + self._value[self._caret :]
                    self._caret -= 1
                    self._clear_feedback()
                return SheetStep()
            if k == "delete":
                if self._caret < len(self._value):
                    self._value = self._value[: self._caret] + self._value[self._caret + 1 :]
                    self._clear_feedback()
                return SheetStep()
            if k == "ctrl_u":
                if self._caret > 0:
                    self._value = self._value[self._caret :]
                    self._caret = 0
                else:
                    self._value = ""
                    self._caret = 0
                self._clear_feedback()
                return SheetStep()
            if k == "ctrl_k":
                self._value = self._value[: self._caret]
                self._clear_feedback()
                return SheetStep()
            if k == "ctrl_w":
                before = self._value[: self._caret].rstrip()
                idx = before.rfind(" ")
                new_before = before[: idx + 1] if idx != -1 else ""
                self._value = new_before + self._value[self._caret :]
                self._caret = len(new_before)
                self._clear_feedback()
                return SheetStep()
            return None

        return None


__all__ = ["OAuthCallbackSheet"]
