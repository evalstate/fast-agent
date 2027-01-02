"""Phase 3A tests: toolkit-neutral elicitation validation, ElicitationInteractiveSheet v2,
SheetFrame.preview_share, and deadlock-free OAuthCallbackSheet + mcp/oauth_prompt.
"""

from __future__ import annotations

import ast
import asyncio
import pathlib
import threading
from typing import Any
from unittest.mock import patch

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from fast_agent.human_input.elicitation_validation import (
    ElicitationFieldSpec,
    FieldVerdict,
    is_multiline_field,
    parse_elicitation_field_specs,
    validate_field,
)
from fast_agent.mcp.oauth_callback_parse import (
    callback_uri_matches_expected,
    extract_oauth_callback_params,
)
from fast_agent.mcp.oauth_client import (
    OAuthFlowCancelledError,
    _capture_pasted_oauth_callback,
    _OAuthCallbackContext,
)
from fast_agent.mcp.oauth_prompt import (
    OAuthCallbackPromptRequest,
    resolve_live_oauth_callback_prompt,
    use_live_oauth_callback_prompt,
)
from fast_agent.ui.live.model import (
    ElicitationFieldSpec as ModelElicitationFieldSpec,
)
from fast_agent.ui.live.model import (
    ElicitationResponsePayload,
    ElicitationSheetRequest,
)
from fast_agent.ui.live.oauth_sheet import OAuthCallbackSheet
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    ElicitationInteractiveSheet,
    KeyEvent,
    PasteEvent,
    SheetFrame,
    SheetHint,
    SheetHost,
    SheetRow,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.styles import UNICODE_GLYPHS
from fast_agent.ui.sheet_hints import format_hints_plain

# ---------------------------------------------------------------------------
# 1. SheetFrame.preview_share
# ---------------------------------------------------------------------------


def test_sheet_frame_preview_share_default_and_expanded() -> None:
    preview = [Text(f"preview line {i}") for i in range(10)]
    rows = [SheetRow(key=f"r{i}", label=f"row {i}") for i in range(3)]

    default_frame = SheetFrame(
        title="demo", rows=rows, preview=preview, hints=(SheetHint("esc", "close", 5),)
    )
    assert default_frame.preview_share == pytest.approx(0.33)
    default_lines = layout_frame(default_frame, cols=80, max_rows=14, glyphs=UNICODE_GLYPHS)
    default_prev = [ln.plain for ln, _ in default_lines if "preview line" in ln.plain]

    expanded_frame = SheetFrame(
        title="demo",
        rows=rows,
        preview=preview,
        hints=(SheetHint("esc", "close", 5),),
        preview_share=0.6,
    )
    expanded_lines = layout_frame(expanded_frame, cols=80, max_rows=14, glyphs=UNICODE_GLYPHS)
    expanded_prev = [ln.plain for ln, _ in expanded_lines if "preview line" in ln.plain]

    assert len(expanded_prev) > len(default_prev)
    assert len(expanded_lines) <= 14


# ---------------------------------------------------------------------------
# 2. Toolkit-neutral elicitation_validation.py
# ---------------------------------------------------------------------------


def test_elicitation_validation_has_zero_ui_imports() -> None:
    assert ElicitationFieldSpec is ModelElicitationFieldSpec
    src_path = pathlib.Path("src/fast_agent/human_input/elicitation_validation.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for mod in imported:
        assert not mod.startswith(("textual", "prompt_toolkit", "fast_agent.ui.live")), (
            f"Forbidden UI import in elicitation_validation.py: {mod}"
        )


def test_is_multiline_field_and_parse_specs() -> None:
    assert is_multiline_field({"type": "string", "maxLength": 200}) is True
    assert is_multiline_field({"type": "string", "maxLength": 100}) is False
    assert is_multiline_field({"type": "string", "format": "textarea"}) is True
    assert is_multiline_field({"type": "string", "default": "line1\nline2"}) is True
    assert is_multiline_field({"type": "integer", "maxLength": 500}) is False

    schema: dict[str, Any] = {
        "type": "object",
        "required": ["email", "labels"],
        "properties": {
            "email": {
                "type": "string",
                "title": "Email",
                "format": "email",
                "minLength": 5,
                "maxLength": 80,
            },
            "code": {
                "type": "string",
                "pattern": r"[A-Z]{3}-\d+",
            },
            "notes": {
                "type": "string",
                "maxLength": 500,
            },
            "labels": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {
                    "type": "string",
                    "enum": ["bug", "ui", "docs"],
                    "enumNames": ["Bug", "UI", "Docs"],
                },
            },
            "priority": {
                "type": "string",
                "oneOf": [
                    {"const": "low", "title": "Low"},
                    {"const": "high", "title": "High"},
                ],
            },
        },
    }
    specs = parse_elicitation_field_specs(schema)
    by_name = {s.name: s for s in specs}

    assert by_name["email"].required is True
    assert by_name["email"].format == "email"
    assert by_name["email"].min_length == 5
    assert by_name["email"].max_length == 80
    assert by_name["email"].multiline is False

    assert by_name["code"].pattern == r"[A-Z]{3}-\d+"
    assert by_name["notes"].multiline is True

    assert by_name["labels"].kind == "multi_enum"
    assert by_name["labels"].min_items == 1
    assert by_name["labels"].max_items == 2
    assert by_name["labels"].options == [("bug", "Bug"), ("ui", "UI"), ("docs", "Docs")]

    assert by_name["priority"].kind == "enum"
    assert by_name["priority"].required is False
    assert by_name["priority"].options == [("low", "Low"), ("high", "High")]


def test_validate_field_rules() -> None:
    # Optional empty string -> omit=True (NOT "")
    opt_str = ElicitationFieldSpec(name="bio", title="Bio", kind="string", required=False)
    assert validate_field(opt_str, "") == FieldVerdict(None, omit=True)

    # Required empty string -> error
    req_str = ElicitationFieldSpec(name="name", title="Name", kind="string", required=True)
    assert validate_field(req_str, "").error is not None

    # min_length / max_length Old-TUI wording
    len_str = ElicitationFieldSpec(name="s", title="S", kind="string", min_length=5, max_length=8)
    assert validate_field(len_str, "ab").error == "Need 3 more chars"
    assert validate_field(len_str, "1234567890").error == "Too long by 2 chars"
    assert validate_field(len_str, "12345") == FieldVerdict("12345")

    # Pattern with DOTALL and safe against invalid regex
    pat_str = ElicitationFieldSpec(name="p", title="P", kind="string", pattern=r"a.+b")
    assert validate_field(pat_str, "a\nb") == FieldVerdict("a\nb")
    assert validate_field(pat_str, "xyz").error is not None
    bad_pat = ElicitationFieldSpec(name="bp", title="BP", kind="string", pattern=r"[unclosed")
    assert validate_field(bad_pat, "anything") == FieldVerdict("anything")

    # Formats: email, uri/url, date, date-time
    email_spec = ElicitationFieldSpec(name="e", title="E", kind="string", format="email")
    assert validate_field(email_spec, "not-an-email").error is not None
    assert validate_field(email_spec, "user@example.com") == FieldVerdict("user@example.com")

    uri_spec = ElicitationFieldSpec(name="u", title="U", kind="string", format="uri")
    assert validate_field(uri_spec, "not a url").error is not None
    assert validate_field(uri_spec, "https://example.com/x") == FieldVerdict(
        "https://example.com/x"
    )

    date_spec = ElicitationFieldSpec(name="d", title="D", kind="string", format="date")
    assert validate_field(date_spec, "2026-99-99").error is not None
    assert validate_field(date_spec, "2026-12-09") == FieldVerdict("2026-12-09")

    dt_spec = ElicitationFieldSpec(name="dt", title="DT", kind="string", format="date-time")
    assert validate_field(dt_spec, "bad-dt").error is not None
    assert validate_field(dt_spec, "2026-12-09T10:30:00Z") == FieldVerdict("2026-12-09T10:30:00Z")

    # Integer rejecting bool + bounds
    int_spec = ElicitationFieldSpec(name="n", title="N", kind="integer", minimum=1, maximum=10)
    assert validate_field(int_spec, True).error is not None
    assert validate_field(int_spec, "0").error == "Must be ≥ 1"
    assert validate_field(int_spec, "11").error == "Must be ≤ 10"
    assert validate_field(int_spec, "7") == FieldVerdict(7)

    # Number rejecting nan / inf / -inf
    num_spec = ElicitationFieldSpec(name="x", title="X", kind="number", minimum=0.0)
    assert validate_field(num_spec, "nan").error is not None
    assert validate_field(num_spec, "inf").error is not None
    assert validate_field(num_spec, "-inf").error is not None
    assert validate_field(num_spec, "-0.5").error == "Must be ≥ 0"
    assert validate_field(num_spec, "3.25") == FieldVerdict(3.25)

    # Optional unset enum -> omit=True; required unset enum -> error
    opt_enum = ElicitationFieldSpec(
        name="env",
        title="Env",
        kind="enum",
        required=False,
        options=[("dev", "Dev"), ("prod", "Prod")],
    )
    assert validate_field(opt_enum, None) == FieldVerdict(None, omit=True)
    assert validate_field(opt_enum, "") == FieldVerdict(None, omit=True)
    assert validate_field(opt_enum, "staging").error is not None
    assert validate_field(opt_enum, "prod") == FieldVerdict("prod")

    req_enum = ElicitationFieldSpec(
        name="env", title="Env", kind="enum", required=True, options=[("dev", "Dev")]
    )
    assert validate_field(req_enum, None).error is not None

    # multi_enum min_items / max_items / required
    multi_spec = ElicitationFieldSpec(
        name="tags",
        title="Tags",
        kind="multi_enum",
        required=True,
        min_items=2,
        max_items=3,
        options=[("a", "A"), ("b", "B"), ("c", "C"), ("d", "D")],
    )
    assert validate_field(multi_spec, []).error is not None
    assert validate_field(multi_spec, ["a"]).error == "At least 2 selections required"
    assert validate_field(multi_spec, ["a", "b", "c", "d"]).error == "Maximum 3 selections allowed"
    assert validate_field(multi_spec, ["a", "z"]).error is not None
    assert validate_field(multi_spec, ["a", "c"]) == FieldVerdict(["a", "c"])


# ---------------------------------------------------------------------------
# 3. ElicitationInteractiveSheet v2
# ---------------------------------------------------------------------------


def test_elicitation_sheet_vertical_multi_enum_and_honest_folding() -> None:
    small_opts = [("bug", "Bug"), ("ui", "UI"), ("docs", "Docs")]
    large_opts = [(f"o{i}", f"Option {i}") for i in range(7)]
    req = ElicitationSheetRequest(
        request_id="r1",
        server_name="github",
        agent_name="triage",
        message="Pick labels",
        mode="form",
        fields=[
            ElicitationFieldSpec(
                name="small", title="Small", kind="multi_enum", options=small_opts
            ),
            ElicitationFieldSpec(
                name="large", title="Large", kind="multi_enum", options=large_opts
            ),
        ],
    )
    sheet = ElicitationInteractiveSheet(req)
    frame = sheet.frame()

    small_parent = next(r for r in frame.rows if r.key == "small")
    large_parent = next(r for r in frame.rows if r.key == "large")
    assert small_parent.folded is None  # <= 6 options -> never foldable
    assert large_parent.folded is True  # > 6 options starts folded when unfocused

    # Child rows at depth=1 with marked=False initially
    small_children = [r for r in frame.rows if r.key.startswith("small:")]
    assert len(small_children) == 3
    assert all(r.depth == 1 and r.folded is None and r.marked is False for r in small_children)

    # Space toggles option 0, Down moves to option 1, Enter toggles option 1
    assert sheet.handle(TextEvent(" ")) is not None
    assert sheet.handle(KeyEvent("down")) is not None
    assert sheet.handle(KeyEvent("enter")) is not None
    assert sheet._values["small"] == ["bug", "ui"]

    # Down past last option moves to next field ("large")
    sheet.handle(KeyEvent("down"))  # -> option 2
    sheet.handle(KeyEvent("down"))  # -> moves to field "large"
    assert sheet.current_field is not None and sheet.current_field.name == "large"

    # Left folds "large" (>6 options), Right unfolds
    sheet.handle(KeyEvent("left"))
    large_parent_folded = next(r for r in sheet.frame().rows if r.key == "large")
    assert large_parent_folded.folded is True
    assert not any(r.key.startswith("large:") for r in sheet.frame().rows)

    sheet.handle(KeyEvent("right"))
    assert next(r for r in sheet.frame().rows if r.key == "large").folded is False


def test_elicitation_sheet_optional_enum_unset_and_reset() -> None:
    req = ElicitationSheetRequest(
        request_id="r2",
        server_name="srv",
        agent_name="ag",
        message="Choose",
        mode="form",
        fields=[
            ElicitationFieldSpec(
                name="priority",
                title="Priority",
                kind="enum",
                required=False,
                options=[("low", "Low"), ("high", "High")],
            )
        ],
    )
    sheet = ElicitationInteractiveSheet(req)
    assert "— not set —" in sheet.frame().rows[0].meta

    # Submit while unset omits the optional enum key
    step = sheet.handle(KeyEvent("ctrl_s"))
    assert step is not None and step.done is True
    assert step.result == ElicitationResponsePayload(action="accept", data={})

    # Right selects first option, Backspace resets to unset
    sheet2 = ElicitationInteractiveSheet(req)
    sheet2.handle(KeyEvent("right"))
    assert "Low" in sheet2.frame().rows[0].meta
    sheet2.handle(KeyEvent("backspace"))
    assert "— not set —" in sheet2.frame().rows[0].meta


def test_elicitation_sheet_multiline_editing_and_navigation() -> None:
    req = ElicitationSheetRequest(
        request_id="r3",
        server_name="jira",
        agent_name="qa",
        message="Details",
        mode="form",
        fields=[
            ElicitationFieldSpec(name="title", title="Title", kind="string", default="Bug"),
            ElicitationFieldSpec(
                name="steps",
                title="Steps",
                kind="string",
                max_length=200,
                multiline=True,
                default="L1\nL2\nL3\nL4\nL5\nL6",
            ),
        ],
    )
    sheet = ElicitationInteractiveSheet(req)
    sheet.handle(KeyEvent("tab"))
    assert sheet.current_field is not None and sheet.current_field.name == "steps"

    # More than five lines shows the hidden count. Only advertise an available editor.
    frame = sheet.frame()
    assert any("⋯ +1 line" in r.meta for r in frame.rows)
    assert all("ctrl+e" not in r.meta for r in frame.rows)
    main_row = next(r for r in frame.rows if r.key == "steps")
    assert main_row.trail == f"{len('L1\nL2\nL3\nL4\nL5\nL6')}/200"
    assert any(CARET_SENTINEL in r.meta for r in frame.rows)

    # Alt+Enter inserts newline on multiline field
    sheet.handle(KeyEvent("alt_enter"))
    sheet.handle(TextEvent("L7"))
    assert sheet._values["steps"].endswith("\nL7")

    for alias in ("shift_enter", "ctrl_m"):
        sheet._values["steps"] = "draft"
        sheet._carets["steps"] = len("draft")
        sheet.handle(KeyEvent(alias))
        assert sheet._values["steps"] == "draft\n"

    sheet._values["steps"] = "L1\nL2\nL3\nL4\nL5\nL6\nL7"
    sheet._carets["steps"] = len(sheet._values["steps"])

    # Up moves line-by-line inside multiline field without leaving field
    for _ in range(6):
        sheet.handle(KeyEvent("up"))
    assert sheet.current_field is not None and sheet.current_field.name == "steps"
    # One more Up from line 0 moves to previous field ("title")
    sheet.handle(KeyEvent("up"))
    assert sheet.current_field is not None and sheet.current_field.name == "title"


@pytest.mark.asyncio
async def test_elicitation_sheet_ctrl_e_external_editor_effect() -> None:
    async def fake_editor(text: str, caret: int) -> tuple[str, int]:
        return f"{text} [edited]", len(text) + 9

    req = ElicitationSheetRequest(
        request_id="r4",
        server_name="srv",
        agent_name="ag",
        message="Edit me",
        mode="form",
        fields=[ElicitationFieldSpec(name="body", title="Body", kind="string", default="hello")],
    )
    sheet = ElicitationInteractiveSheet(req, edit_fn=fake_editor)
    redraws = 0

    def _on_redraw() -> None:
        nonlocal redraws
        redraws += 1

    host = SheetHost(sheet, on_redraw=_on_redraw)
    assert host.handle_event(KeyEvent("ctrl_e")) is True
    await asyncio.sleep(0.05)
    assert sheet._values["body"] == "hello [edited]"
    assert redraws >= 1


def test_elicitation_sheet_blur_and_submit_validation_and_actions() -> None:
    req = ElicitationSheetRequest(
        request_id="r5",
        server_name="github",
        agent_name="agent",
        message="Create issue",
        mode="form",
        fields=[
            ElicitationFieldSpec(name="title", title="Title", kind="string", required=True),
            ElicitationFieldSpec(
                name="email", title="Email", kind="string", required=True, format="email"
            ),
        ],
    )
    sheet = ElicitationInteractiveSheet(req)

    # Blur untouched field 0 -> no premature required error on blur
    sheet.handle(KeyEvent("tab"))
    assert sheet.current_field is not None and sheet.current_field.name == "email"
    assert [r for r in sheet.frame().rows if r.key == "title:error"] == []

    # Type invalid email, blur back to field 0 -> touched email validates on blur with ✗ in meta
    sheet.handle(TextEvent("bad-email"))
    sheet.handle(KeyEvent("shift_tab"))
    email_errs = [r for r in sheet.frame().rows if r.key == "email:error"]
    assert len(email_errs) == 1
    assert email_errs[0].state_glyph == ""
    assert email_errs[0].meta.startswith("✗ ")
    assert email_errs[0].meta_slot == "state.fail"
    assert email_errs[0].wrap_meta is True

    # Submit -> validates all fields including untouched required title
    step = sheet.handle(KeyEvent("ctrl_s"))
    assert step is not None and step.done is False
    assert sheet.current_field is not None and sheet.current_field.name == "title"
    frame = sheet.frame()
    assert frame.status_kind == "error"
    assert frame.status == "2 fields need attention"
    assert not frame.status.startswith("✗")

    # Unhandled key in form mode (ctrl_o) is consumed as a no-op SheetStep()
    step_unhandled = sheet.handle(KeyEvent("ctrl_o"))
    assert step_unhandled is not None and step_unhandled.done is False

    # Two-step Ctrl+X confirm -> first press warns, second press disables server
    step_x1 = sheet.handle(KeyEvent("ctrl_x"))
    assert step_x1 is not None and step_x1.done is False
    assert (
        "Press ctrl+x again to disable prompts from github for this session."
        in sheet.frame().status
    )
    step_x2 = sheet.handle(KeyEvent("ctrl_x"))
    assert step_x2 is not None and step_x2.done is True
    assert step_x2.result == ElicitationResponsePayload(action="disable_server", data=None)

    # Layout invariants at 120, 72, and 40 cols
    for cols in (120, 72, 40):
        rendered = layout_frame(frame, cols=cols, max_rows=14, glyphs=UNICODE_GLYPHS)
        assert len(rendered) <= 14
        for ln, _ in rendered:
            assert cell_len(ln.plain.replace(CARET_SENTINEL, "")) <= cols


def _rendered_links(lines: list[tuple[Text, bool]]) -> set[str]:
    console = Console()
    return {
        segment.style.link
        for line, _ in lines
        for segment in console.render(line)
        if segment.style and segment.style.link
    }


def test_elicitation_sheet_url_consent_security_and_actions() -> None:
    copied: list[str] = []
    url = "https://linear.app:8443/oauth/authorize?client_id=fa"
    req = ElicitationSheetRequest(
        request_id="u1",
        server_name="linear",
        agent_name="planner",
        message="Authorize Linear",
        mode="url",
        url=url,
    )
    sheet = ElicitationInteractiveSheet(req, copy_fn=lambda u: copied.append(u))
    for cols in (120, 72, 40):
        sheet.set_viewport(cols, 18)
        lines = layout_frame(sheet.frame(), cols=cols, max_rows=8, glyphs=UNICODE_GLYPHS)
        assert _rendered_links(lines) == {url}
        assert any("linear.app:8443" in line.plain for line, _ in lines)
        assert all("client_id=fa" not in line.plain for line, _ in lines)

    step_copy = sheet.handle(KeyEvent("ctrl_y"))
    assert step_copy is not None and not step_copy.done
    assert copied == [url]
    assert sheet.frame().status == "copied URL"

    review = sheet.handle(KeyEvent("enter"))
    assert review is not None and not review.done
    accept = sheet.handle(KeyEvent("enter"))
    assert accept is not None and accept.done
    assert accept.result == ElicitationResponsePayload(action="accept", data={})


@pytest.mark.parametrize(
    "bad_url",
    [None, "javascript:alert(1)", "file:///etc/passwd", "https://[bad?secret=hide"],
)
def test_invalid_url_consent_remains_declineable(bad_url: str | None) -> None:
    copied: list[str] = []
    sheet = ElicitationInteractiveSheet(
        ElicitationSheetRequest(
            request_id="u2",
            server_name="test",
            agent_name="ag",
            message="Click",
            mode="url",
            url=bad_url,
        ),
        copy_fn=lambda u: copied.append(u),
    )
    assert _rendered_links(layout_frame(sheet.frame(), 40, 8)) == set()
    for key in ("ctrl_y", "enter", "enter", "ctrl_s"):
        step = sheet.handle(KeyEvent(key))
        assert step is not None and not step.done
        assert sheet.frame().status_kind == "error"
        assert "Blocked URL" in sheet.frame().status
        assert "secret=hide" not in sheet.frame().status
    assert copied == []
    decline = sheet.handle(KeyEvent("ctrl_d"))
    assert decline is not None and decline.done
    assert decline.result == ElicitationResponsePayload(action="decline")


def test_copy_errors_do_not_disclose_url_or_accept_consent() -> None:
    url = "https://example.com/oauth?secret=hide"

    def copy_error(value: str) -> bool:
        raise RuntimeError(f"private copy error: {value}")

    elicitation = ElicitationInteractiveSheet(
        ElicitationSheetRequest("url", "server", "", "", mode="url", url=url),
        copy_fn=copy_error,
    )
    shown: list[str] = []
    oauth = OAuthCallbackSheet(
        OAuthCallbackPromptRequest("server", url, "", None, ""),
        copy_fn=copy_error,
        show_url_fn=shown.append,
    )
    for sheet in (elicitation, oauth):
        step = sheet.handle(KeyEvent("ctrl_y"))
        assert step is not None and not step.done
        assert "private copy error" not in (sheet.frame().status or "")
        assert url not in (sheet.frame().status or "")
    assert elicitation.frame().status == "Failed to copy URL."
    # The login link has no other visible form, so it is posted to the transcript.
    assert shown == [url]
    assert oauth.frame().status == "Couldn't copy. The full URL is shown above."
    step = elicitation.handle(KeyEvent("enter"))
    assert step is not None and not step.done


# ---------------------------------------------------------------------------
# 4. OAuthCallbackSheet + oauth_prompt + _capture_pasted_oauth_callback
# ---------------------------------------------------------------------------


def test_oauth_callback_parse_and_sheet_validation() -> None:
    parsed = extract_oauth_callback_params("http://localhost:3030/callback?code=abc123&state=s1")
    assert parsed.code == "abc123"
    assert parsed.state == "s1"

    assert callback_uri_matches_expected(
        "http://127.0.0.1:3030/callback?code=x", "http://localhost:3030/callback"
    )
    assert not callback_uri_matches_expected(
        "https://evil.example/callback?code=x", "http://localhost:3030/callback"
    )

    copied: list[str] = []
    req = OAuthCallbackPromptRequest(
        server_name="linear",
        authorization_url="https://linear.app/oauth/authorize?client_id=fa",
        redirect_uri="http://localhost:3030/callback",
        abort_event=None,
        reason="local callback server unavailable: port 3030 in use",
    )
    sheet = OAuthCallbackSheet(req, copy_fn=lambda u: copied.append(u))

    # Empty Enter stays open with error (no leading glyph)
    step_empty = sheet.handle(KeyEvent("enter"))
    assert step_empty is not None and step_empty.done is False
    assert sheet.frame().status_kind == "error"
    assert not sheet.frame().status.startswith("✗")

    # Bad paste (missing code=) stays open with inline error
    sheet.handle(PasteEvent("https://linear.app/settings\n"))
    step_bad = sheet.handle(KeyEvent("enter"))
    assert step_bad is not None and step_bad.done is False
    assert sheet.frame().status_kind == "error"
    assert "missing authorization code" in sheet.frame().status.lower()

    # Mismatched redirect_uri with code= warns on first Enter, accepts on second Enter
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(PasteEvent("http://localhost:9999/other?code=xyz\r\n"))
    step_warn = sheet.handle(KeyEvent("enter"))
    assert step_warn is not None and step_warn.done is False
    assert sheet.frame().status_kind == "warning"
    step_accept_warn = sheet.handle(KeyEvent("enter"))
    assert step_accept_warn is not None and step_accept_warn.done is True
    assert step_accept_warn.result == "http://localhost:9999/other?code=xyz"

    # Explicit copy does not submit; the terminal receives the exact OSC8 target.
    sheet2 = OAuthCallbackSheet(req, copy_fn=lambda u: copied.append(u))
    copy = sheet2.handle(KeyEvent("ctrl_y"))
    assert copy is not None and not copy.done
    assert copied == [req.authorization_url]

    for cols in (120, 72, 40):
        sheet2.set_viewport(cols, 18)
        rendered = layout_frame(sheet2.frame(), cols=cols, max_rows=14, glyphs=UNICODE_GLYPHS)
        assert _rendered_links(rendered) == {req.authorization_url}
        assert len(rendered) <= 14
        for ln, _ in rendered:
            assert cell_len(ln.plain.replace(CARET_SENTINEL, "")) <= cols

    # Esc cancels with None
    cancel = sheet2.handle(KeyEvent("escape"))
    assert cancel is not None and cancel.done is True and cancel.result is None


@pytest.mark.parametrize("cols", [120, 40, 32])
def test_device_oauth_waits_for_external_approval_and_copies_complete_link(cols: int) -> None:
    manual = "https://github.com/login/device"
    complete = f"{manual}?user_code=ABCD-EFGH&state=private"
    request = OAuthCallbackPromptRequest(
        "github",
        complete,
        "",
        None,
        "private reason",
        device_user_code="ABCD-EFGH",
        device_verification_uri=manual,
    )
    copied: list[str] = []
    sheet = OAuthCallbackSheet(request, copy_fn=copied.append)
    sheet.set_viewport(cols, 16)
    frame = sheet.frame()
    assert frame.input_value is None
    assert {hint.key for hint in frame.hints} == {"ctrl+y", "ctrl+k", "esc"}

    for event in (
        TextEvent("private"),
        PasteEvent("https://example.com/cb?code=private"),
        KeyEvent("enter"),
        KeyEvent("ctrl_y"),
    ):
        step = sheet.handle(event)
        assert step is not None and not step.done
    assert copied == [complete]
    sheet.handle(KeyEvent("ctrl_k"))
    assert copied == [complete, "ABCD-EFGH"]

    rendered = layout_frame(sheet.frame(), cols=cols, max_rows=7)
    assert _rendered_links(rendered) == {complete, manual}
    assert all(not caret and line.cell_len < cols for line, caret in rendered)
    visible = "\n".join(line.plain for line, _ in rendered)
    assert "ABCD-EFGH" in visible
    assert manual in "".join(line.plain.strip() for line, _ in rendered)
    assert "private" not in visible and "user_code=" not in visible
    assert "callback" not in visible and "submit" not in visible

    cancel = sheet.handle(KeyEvent("escape"))
    assert cancel is not None and cancel.done and cancel.result is None


def test_device_without_a_prefilled_link_explains_manual_entry() -> None:
    url = "https://example.com/device"
    sheet = OAuthCallbackSheet(
        OAuthCallbackPromptRequest(
            "test", url, "", None, "", device_user_code="ABCD-EFGH", device_verification_uri=url
        )
    )
    lines = layout_frame(sheet.frame(), 80, 10)
    assert "Enter code: ABCD-EFGH" in "\n".join(line.plain for line, _ in lines)
    assert _rendered_links(lines) == {url}


def test_device_oauth_copy_failure_keeps_link_out_of_transcript() -> None:
    manual = "https://example.com/device"
    request = OAuthCallbackPromptRequest(
        "test",
        f"{manual}?user_code=ABCD-EFGH",
        "",
        None,
        "",
        device_user_code="ABCD-EFGH",
        device_verification_uri=manual,
    )
    transcript: list[str] = []
    sheet = OAuthCallbackSheet(request, copy_fn=lambda _: False, show_url_fn=transcript.append)
    sheet.set_viewport(40, 16)
    step = sheet.handle(KeyEvent("ctrl_y"))
    assert step is not None and not step.done
    assert transcript == []
    assert sheet.frame().status_kind == "warning"
    visible = "\n".join(line.plain for line, _ in layout_frame(sheet.frame(), 40, 6))
    assert manual in visible and "ABCD-EFGH" in visible and "user_code=" not in visible


@pytest.mark.asyncio
async def test_live_oauth_prompt_resolution_and_capture_without_stdin_or_stderr() -> None:
    seen_reqs: list[OAuthCallbackPromptRequest] = []

    async def fake_prompt(req: OAuthCallbackPromptRequest) -> str | None:
        seen_reqs.append(req)
        return "http://localhost:3030/callback?code=live_code&state=st42"

    ctx = _OAuthCallbackContext(
        event_handler=None,
        server_name="linear",
        emit_console_output=True,
        abort_event=threading.Event(),
        selected_redirect_port=3030,
        redirect_path="/callback",
        allow_paste_fallback=True,
        authorization_url="https://linear.app/oauth/authorize",
    )

    with (
        patch("fast_agent.mcp.oauth_client._safe_stderr_write") as mock_stderr,
        patch("fast_agent.mcp.oauth_client._read_callback_url_with_abort") as mock_stdin,
        use_live_oauth_callback_prompt(fake_prompt, push_process_global=True),
    ):
        assert resolve_live_oauth_callback_prompt() is fake_prompt
        res = await _capture_pasted_oauth_callback(ctx, reason="port 3030 in use")

    assert res == "http://127.0.0.1:3030/callback?code=live_code&state=st42"
    assert len(seen_reqs) == 1
    assert seen_reqs[0].authorization_url == "https://linear.app/oauth/authorize"
    assert seen_reqs[0].redirect_uri == "http://127.0.0.1:3030/callback"
    assert seen_reqs[0].reason == "port 3030 in use"
    mock_stderr.assert_not_called()
    mock_stdin.assert_not_called()
    assert resolve_live_oauth_callback_prompt() is None


@pytest.mark.asyncio
async def test_live_oauth_prompt_abort_event_cancels_cleanly() -> None:
    abort_event = threading.Event()
    started = asyncio.Event()

    async def hanging_prompt(_req: OAuthCallbackPromptRequest) -> str | None:
        started.set()
        await asyncio.sleep(30)
        return None

    ctx = _OAuthCallbackContext(
        event_handler=None,
        server_name="linear",
        emit_console_output=False,
        abort_event=abort_event,
        selected_redirect_port=3030,
        redirect_path="/callback",
        allow_paste_fallback=True,
    )

    with use_live_oauth_callback_prompt(hanging_prompt):
        task = asyncio.create_task(_capture_pasted_oauth_callback(ctx))
        await started.wait()
        abort_event.set()
        with pytest.raises(OAuthFlowCancelledError):
            await task


# ---------------------------------------------------------------------------
# 6. Phase 3 Security & UX Fixes (URL parsing, arming, multiline, enum, MCP URL, async $EDITOR)
# ---------------------------------------------------------------------------


def test_parse_safe_http_url_malformed_and_idna_punycode() -> None:
    from fast_agent.mcp.oauth_callback_parse import SafeHttpUrlInfo, parse_safe_http_url

    assert parse_safe_http_url("http://[bad") is None
    assert parse_safe_http_url("http://example.com:99999/cb") is None
    assert parse_safe_http_url("javascript:alert(1)") is None
    assert parse_safe_http_url("file:///etc/passwd") is None
    assert parse_safe_http_url("https:///no-host") is None

    ascii_info = parse_safe_http_url("https://linear.app/oauth")
    assert ascii_info == SafeHttpUrlInfo(
        url="https://linear.app/oauth",
        scheme="https",
        host="linear.app",
        display_host="linear.app",
    )

    idn_info = parse_safe_http_url("https://münchen.de/oauth")
    assert idn_info is not None
    assert "xn--mnchen-3ya.de" in idn_info.display_host
    assert idn_info.display_host.startswith("münchen.de (")

    # Malformed URLs do not raise ValueError from extract/match helpers
    with pytest.raises(RuntimeError):
        extract_oauth_callback_params("http://[bad?code=1")
    with pytest.raises(RuntimeError):
        extract_oauth_callback_params("http://example.com:99999/cb?code=1")
    assert callback_uri_matches_expected("http://[bad", "http://localhost:3030/cb") is False
    assert (
        callback_uri_matches_expected("http://example.com:99999/cb", "http://localhost:3030/cb")
        is False
    )


def test_oauth_sheet_validation_and_status_do_not_expose_query_or_exception() -> None:
    url = "https://münchen.de/login/oauth/authorize?client_id=private-1"
    req = OAuthCallbackPromptRequest(
        server_name="github",
        redirect_uri="http://localhost:33418/oauth/callback?client_id=private-2",
        authorization_url=url,
        abort_event=None,
        reason="private exception: https://example.com?token=private-3",
    )
    sheet = OAuthCallbackSheet(req)
    frame = sheet.frame()
    assert frame.input_placeholder.startswith("paste callback URL (http://localhost:33418")
    assert "Open the link" in frame.status
    assert "private-" not in frame.status

    lines = layout_frame(frame, cols=72, max_rows=14, glyphs=UNICODE_GLYPHS)
    assert _rendered_links(lines) == {url}
    joined = "\n".join(ln.plain for ln, _ in lines)
    assert "münchen.de (xn--mnchen-3ya.de)" in joined
    assert "private-" not in joined

    # Malformed URL with a code must still be rejected, with no raw input in the error.
    sheet.handle(PasteEvent("http://[bad?code=private-4"))
    for _ in range(2):
        step_bad = sheet.handle(KeyEvent("enter"))
        assert step_bad is not None and not step_bad.done
        assert sheet.frame().status_kind == "error"
        assert sheet.frame().status.startswith("Invalid callback URL")
        assert "private-" not in sheet.frame().status

    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(
        PasteEvent(
            "http://localhost:33418/oauth/callback?error=access_denied&error_description=private-5"
        )
    )
    step_err = sheet.handle(KeyEvent("enter"))
    assert step_err is not None and not step_err.done
    assert "Authorization denied" in sheet.frame().status
    assert "authorization link to retry" in sheet.frame().status
    assert "private-" not in sheet.frame().status

    # Narrow render keeps anchors and the validated destination visible.
    rendered_40 = layout_frame(sheet.frame(), cols=40, max_rows=14, glyphs=UNICODE_GLYPHS)
    joined_40 = "\n".join(ln.plain for ln, _ in rendered_40)
    assert "enter submit" in joined_40
    assert "esc cancel" in joined_40
    assert "münchen.de" in joined_40
    assert _rendered_links(rendered_40) == {url}


def test_oauth_sheet_does_not_link_or_copy_invalid_authorization_url() -> None:
    copied: list[str] = []
    sheet = OAuthCallbackSheet(
        OAuthCallbackPromptRequest("test", "file:///etc/passwd", "", None, ""),
        copy_fn=lambda u: copied.append(u),
    )
    assert _rendered_links(layout_frame(sheet.frame(), 40, 8)) == set()
    step = sheet.handle(KeyEvent("ctrl_y"))
    assert step is not None and not step.done
    assert copied == []
    assert sheet.frame().status == "No valid authorization link."


@pytest.mark.asyncio
async def test_sheet_host_arming_window_blocks_type_ahead() -> None:
    req = ElicitationSheetRequest(
        request_id="arm1",
        server_name="github",
        agent_name="dev",
        message="Enter name",
        mode="form",
        fields=[ElicitationFieldSpec(name="name", title="Name", kind="string", required=True)],
    )
    sheet = ElicitationInteractiveSheet(req)
    host = SheetHost(sheet, arm_delay_s=0.15)
    assert host.is_armed() is False
    assert host.frame().status == "input paused briefly"

    # Type-ahead text, enter, and ctrl_x are absorbed safely without mutating/closing
    assert host.handle_event(TextEvent("abc")) is True
    assert host.handle_event(KeyEvent("enter")) is True
    assert host.handle_event(KeyEvent("ctrl_x")) is True
    assert sheet._values["name"] == ""
    assert host.closed is False

    # Escape still works immediately even while unarmed
    host2 = SheetHost(ElicitationInteractiveSheet(req), arm_delay_s=0.5)
    assert host2.handle_event(KeyEvent("escape")) is True
    assert host2.closed is True

    # After arming window elapses, typing works normally
    await asyncio.sleep(0.18)
    assert host.is_armed() is True
    assert host.handle_event(TextEvent("ok")) is True
    assert sheet._values["name"] == "ok"


def test_elicitation_multiline_last_field_enter_and_required_enum_and_url_two_step() -> None:
    # 1. Multiline last field: Enter inserts newline, never submits
    req_ml = ElicitationSheetRequest(
        request_id="ml1",
        server_name="srv",
        agent_name="ag",
        message="Notes",
        mode="form",
        can_disable_server=False,
        fields=[ElicitationFieldSpec(name="notes", title="Notes", kind="string", multiline=True)],
    )
    sheet_ml = ElicitationInteractiveSheet(req_ml)
    assert "ctrl+x" not in format_hints_plain(sheet_ml.frame().hints)
    step_cx = sheet_ml.handle(KeyEvent("ctrl_x"))
    assert step_cx is not None and step_cx.done is False
    sheet_ml.handle(TextEvent("line1"))
    step_enter = sheet_ml.handle(KeyEvent("enter"))
    assert step_enter is not None and step_enter.done is False
    sheet_ml.handle(TextEvent("line2"))
    assert sheet_ml._values["notes"] == "line1\nline2"
    step_submit = sheet_ml.handle(KeyEvent("ctrl_s"))
    assert step_submit is not None and step_submit.done is True
    assert step_submit.result == ElicitationResponsePayload(
        action="accept", data={"notes": "line1\nline2"}
    )

    # 2. Required enum with default=None starts unset and fails validation until chosen
    req_enum = ElicitationSheetRequest(
        request_id="en1",
        server_name="srv",
        agent_name="ag",
        message="Pick env",
        mode="form",
        fields=[
            ElicitationFieldSpec(
                name="env",
                title="Env",
                kind="enum",
                required=True,
                options=[("dev", "Dev"), ("prod", "Prod")],
            )
        ],
    )
    sheet_en = ElicitationInteractiveSheet(req_enum)
    assert "— choose —" in sheet_en.frame().rows[0].meta
    step_bad = sheet_en.handle(KeyEvent("ctrl_s"))
    assert step_bad is not None and step_bad.done is False
    assert sheet_en.frame().status_kind == "error"
    sheet_en.handle(KeyEvent("right"))
    step_ok = sheet_en.handle(KeyEvent("ctrl_s"))
    assert step_ok is not None and step_ok.done is True
    assert step_ok.result == ElicitationResponsePayload(action="accept", data={"env": "dev"})


@pytest.mark.asyncio
async def test_mcp_url_elicitation_routes_through_live_prompt_and_respects_disable() -> None:
    from typing import cast

    from mcp.types import ElicitRequestURLParams, ElicitResult

    from fast_agent.human_input.elicitation_handler import (
        has_live_elicitation_prompt,
        use_live_elicitation_prompt,
    )
    from fast_agent.human_input.elicitation_state import elicitation_state
    from fast_agent.mcp.elicitation_handlers import make_forms_elicitation_handler

    owner = object()
    server_name = "test_url_elicit_srv_p3"
    elicitation_state.disabled_servers.discard(server_name)
    assert has_live_elicitation_prompt(owner) is False

    seen: list[tuple[str, str, dict | None]] = []
    replies = iter(
        [
            ElicitationResponsePayload(action="decline"),
            ElicitationResponsePayload(action="accept", data={}),
            ElicitationResponsePayload(action="disable_server"),
        ]
    )

    async def fake_live_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        seen.append((request.message, request.server_name, request.raw_schema))
        return next(replies)

    handler = make_forms_elicitation_handler(
        agent_name="dev",
        server_name=server_name,
        owner=owner,
    )
    params = ElicitRequestURLParams(
        mode="url",
        message="Authorize Linear",
        url="https://linear.app/oauth",
        elicitation_id="el-url-1",
    )
    ctx_stub = cast("Any", None)
    try:
        with use_live_elicitation_prompt(fake_live_prompt, owners=(owner,)):
            assert has_live_elicitation_prompt(owner) is True
            res1 = await handler(ctx_stub, params)
            assert isinstance(res1, ElicitResult) and res1.action == "decline"
            assert seen[-1][2] == {"mode": "url", "url": "https://linear.app/oauth"}

            res2 = await handler(ctx_stub, params)
            assert isinstance(res2, ElicitResult) and res2.action == "accept"

            res3 = await handler(ctx_stub, params)
            assert isinstance(res3, ElicitResult) and res3.action == "cancel"
            assert elicitation_state.is_disabled(server_name) is True

            # Subsequent URL elicitation for disabled server auto-cancels without prompting
            before_count = len(seen)
            res4 = await handler(ctx_stub, params)
            assert isinstance(res4, ElicitResult) and res4.action == "cancel"
            assert len(seen) == before_count
    finally:
        elicitation_state.disabled_servers.discard(server_name)


@pytest.mark.asyncio
async def test_edit_in_external_editor_async_kills_subprocess_on_cancel(tmp_path) -> None:
    import os
    import sys

    from fast_agent.ui.prompt.editor import edit_in_external_editor_async

    pid_file = tmp_path / "editor.pid"
    script = tmp_path / "slow_editor.py"
    script.write_text(
        f"import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        f"time.sleep(30)\n",
        encoding="utf-8",
    )
    env = {**os.environ, "VISUAL": f"{sys.executable} {script}", "EDITOR": ""}

    task = asyncio.create_task(edit_in_external_editor_async("hello", env=env))
    # Wait for subprocess to start and write its PID
    for _ in range(50):
        if pid_file.exists():
            break
        await asyncio.sleep(0.05)
    assert pid_file.exists(), "slow_editor did not start in time"
    pid = int(pid_file.read_text(encoding="utf-8").strip())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Subprocess MUST already be dead and reaped before CancelledError escaped!
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
