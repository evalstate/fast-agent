"""Standalone form contracts exercised through the same Live sheet used by chat."""

from __future__ import annotations

from typing import Any, Literal

import pytest
from pydantic import BaseModel, Field
from rich.cells import cell_len

from fast_agent.ui import ElicitationForm, form_dialog
from fast_agent.ui.elicitation_form import build_elicitation_request
from fast_agent.ui.live import standalone
from fast_agent.ui.live.model import ElicitationResponsePayload
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    ElicitationInteractiveSheet,
    KeyEvent,
    PasteEvent,
    TextEvent,
)
from fast_agent.ui.live.stream_terminal import TerminalInputParser


def _sheet(schema: dict[str, Any], *, standalone: bool = True) -> ElicitationInteractiveSheet:
    return ElicitationInteractiveSheet(
        build_elicitation_request(
            schema=schema, message="Provide details", agent_name="planner", server_name="issues"
        ),
        standalone=standalone,
    )


@pytest.mark.parametrize(
    "alias",
    [
        b"\x1b\r",
        b"\x1b\n",
        b"\x1b[13;3u",
        b"\x1b[13;67u",
        b"\x1b[27;2;13~",
        b"\x1b[27;3;13~",
        b"\x1b[109;5u",
        b"\x1b[13;130u",
        b"\x1b[27;5;109~",
    ],
)
def test_modified_enters_edit_only_a_multiline_field(alias: bytes) -> None:
    sheet = _sheet(
        {
            "properties": {
                "notes": {"type": "string", "maxLength": 200},
                "name": {"type": "string"},
                "count": {"type": "integer"},
                "notify": {"type": "boolean"},
                "priority": {"enum": ["low", "high"]},
            }
        }
    )
    parser = TerminalInputParser()
    # Revisit field mode before moving to a short field. Fragment every escape sequence.
    data = (
        b"first"
        + alias
        + b"second\x14"
        + alias
        + b"third\x14\tA"
        + alias
        + b"B\t1"
        + alias
        + b"2\t"
        + alias
        + b"\t"
        + alias
    )
    for byte in data:
        for event in parser.feed(bytes([byte])):
            step = sheet.handle(event)
            assert step is not None and not step.done
    answer = sheet.handle(KeyEvent("enter"))
    assert answer and answer.result == ElicitationResponsePayload(
        action="accept",
        data={"notes": "first\nsecond\nthird", "name": "AB", "count": 12},
    )


def test_standalone_enter_mode_is_scoped_and_hints_follow_focus() -> None:
    schema = {"properties": {"body": {"format": "textarea"}, "name": {"type": "string"}}}
    sheet = _sheet(schema)
    assert any("alt+enter" in h.key for h in sheet.frame().hints)
    sheet.handle(TextEvent("one"))
    sheet.handle(KeyEvent("ctrl_t"))
    assert any(h.key == "enter" and h.verb == "newline" for h in sheet.frame().hints)
    sheet.handle(KeyEvent("enter"))
    sheet.handle(TextEvent("two"))
    sheet.handle(KeyEvent("ctrl_t"))
    sheet.handle(KeyEvent("tab"))
    assert all("alt+enter" not in h.key for h in sheet.frame().hints)
    answer = sheet.handle(KeyEvent("enter"))
    assert answer and answer.result and answer.result.data == {"body": "one\ntwo"}
    other = _sheet(schema).handle(KeyEvent("enter"))
    assert other and other.done


def test_form_accepts_typed_fields_and_preserves_meaningful_whitespace() -> None:
    sheet = _sheet(
        {
            "properties": {
                "count": {"type": "integer", "minimum": 2},
                "ratio": {"type": "number"},
                "notes": {"type": "string", "format": "textarea"},
                "enabled": {"type": "boolean"},
                "choice": {"type": "integer", "enum": [10, 20], "enumNames": ["Ten"]},
                "tags": {"type": "array", "items": {"enum": ["x", "y"]}, "minItems": 1},
            },
            "required": ["count", "choice", "tags"],
        }
    )
    parser = TerminalInputParser()
    for ev in parser.feed(b"7\t3.5\t\x1b[200~  Hello\r\n  there!\x1b[201~\t \t\x1b[C\x1b[C\t "):
        sheet.handle(ev)
    answer = sheet.handle(KeyEvent("ctrl_s"))
    assert (
        answer
        and answer.result
        and answer.result.data
        == {
            "count": 7,
            "ratio": 3.5,
            "notes": "  Hello\n  there!",
            "enabled": True,
            "choice": 20,
            "tags": ["x"],
        }
    )


def test_submit_never_invents_an_enum_selection_and_keeps_explicit_defaults() -> None:
    sheet = _sheet(
        {
            "properties": {
                "required": {
                    "anyOf": [{"const": "yes", "title": "Yes"}, {"const": "no", "title": "No"}]
                },
                "optional": {"enum": ["first", "second"]},
                "with_default": {"type": "boolean", "enum": [False, True], "default": False},
            },
            "required": ["required"],
        }
    )
    attempt = sheet.handle(KeyEvent("enter"))
    assert attempt and not attempt.done
    assert any("Selection is required" in row.meta for row in sheet.frame().rows)
    sheet.handle(KeyEvent("right"))
    submitted = sheet.handle(KeyEvent("enter"))
    assert (
        submitted
        and submitted.result
        and submitted.result.data == {"required": "yes", "with_default": False}
    )


def test_choice_labels_and_values_distinguish_booleans_from_numbers() -> None:
    choices = {"enum": [False, 0, True, 1], "enumNames": ["No", "Zero", "Yes", "One"]}
    sheet = _sheet(
        {
            "properties": {
                "limit": {**choices, "default": 0},
                "flags": {"type": "array", "items": choices, "default": [False, 1]},
            }
        }
    )
    assert "Zero" in sheet.frame().rows[0].meta
    sheet.handle(KeyEvent("right"))
    assert "Yes" in sheet.frame().rows[0].meta
    sheet.handle(KeyEvent("tab"))
    assert [r.label for r in sheet.frame().rows if r.marked] == ["No", "One"]
    sheet.handle(KeyEvent("down"))
    sheet.handle(TextEvent(" "))
    assert [r.label for r in sheet.frame().rows if r.marked] == ["No", "Zero", "One"]
    answer = sheet.handle(KeyEvent("ctrl_s"))
    assert answer and answer.result and answer.result.data
    assert answer.result.data["limit"] is True
    flags = answer.result.data["flags"]
    assert flags == [False, 1, 0] and [type(v) for v in flags] == [bool, int, int]


def test_stale_or_malformed_defaults_never_create_hidden_choices() -> None:
    sheet = _sheet(
        {
            "properties": {
                "count": {"type": "integer", "enum": [0, 1], "default": True},
                "regions": {
                    "type": "array",
                    "items": {"enum": ["west"]},
                    "default": ["east", {"name": "west"}, "west", "west"],
                },
                "notify": {"type": "boolean", "default": "false"},
            }
        }
    )
    assert "not set" in sheet.frame().rows[0].meta
    sheet.handle(KeyEvent("tab"))
    sheet.handle(TextEvent(" "))
    answer = sheet.handle(KeyEvent("ctrl_s"))
    assert answer and answer.result and answer.result.data == {"regions": [], "notify": False}


@pytest.mark.parametrize("limit", [2**63 - 1, 10**500], ids=["int64", "beyond-float"])
def test_integer_range_and_help_preserve_the_exact_limit(limit: int) -> None:
    sheet = _sheet({"properties": {"id": {"type": "integer", "maximum": limit}}})
    assert str(limit) in sheet.frame().rows[0].meta
    sheet.handle(TextEvent(str(limit + 1)))
    invalid = sheet.handle(KeyEvent("enter"))
    assert invalid and not invalid.done
    assert any(f"Must be ≤ {limit}" in row.meta for row in sheet.frame().rows)
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(TextEvent(str(limit)))
    valid = sheet.handle(KeyEvent("enter"))
    assert valid and valid.result and valid.result.data == {"id": limit}


def test_optional_constraints_and_combined_format_length_errors_guide_correction() -> None:
    sheet = _sheet(
        {
            "properties": {
                "nickname": {"anyOf": [{"type": "string", "minLength": 3}, {"type": "null"}]},
                "email": {"type": "string", "format": "email", "minLength": 12},
                "age": {"anyOf": [{"type": "integer", "minimum": 18}, {"type": "null"}]},
                "optional": {"default": "  "},
            }
        }
    )
    for ev in TerminalInputParser().feed(b"Ab\ta@b.com\t17"):
        sheet.handle(ev)
    bad = sheet.handle(KeyEvent("enter"))
    assert bad and not bad.done
    assert sheet.frame().status == "3 fields need attention"
    assert sheet.current_field and sheet.current_field.name == "nickname"
    assert any("Need 1 more char" in row.meta for row in sheet.frame().rows)
    for ev in TerminalInputParser().feed(b"c\t\x15ada@example.com\t\x7f8"):
        sheet.handle(ev)
    good = sheet.handle(KeyEvent("ctrl_s"))
    assert (
        good
        and good.result
        and good.result.data == {"nickname": "Abc", "email": "ada@example.com", "age": 18}
    )


def test_form_keeps_control_sequences_out_of_rows_and_input() -> None:
    sheet = _sheet({"properties": {"note": {"title": "Note\x1b[2J", "description": "Check\x07"}}})
    sheet.handle(PasteEvent("\x1b[31mready\x1b[0m\x07\x13\x1b]0;title\x07"))
    lines = "\n".join(line.plain for line, _ in sheet.render(80, 16))
    assert "\x1b" not in lines and "\x07" not in lines and "ready" in lines
    submit = sheet.handle(KeyEvent("enter"))
    assert submit and submit.result and submit.result.data == {"note": "ready"}


@pytest.mark.parametrize("cols", [38, 48, 62, 100])
def test_form_reflow_keeps_unicode_caret_and_full_counter(cols: int) -> None:
    sheet = _sheet(
        {
            "properties": {
                "city": {"title": "出発地", "type": "string", "maxLength": 80},
                **{f"field-{i}": {"type": "string"} for i in range(12)},
            }
        }
    )
    sheet.handle(TextEvent("東京"))
    for width, height in ((100, 20), (cols, 11), (100, 20)):
        lines = sheet.render(width, height)
        assert len(lines) <= height
        rows = [line.plain.replace(CARET_SENTINEL, "") for line, _ in lines]
        assert all(cell_len(row) <= width for row in rows)
        active = next(row for row in rows if "東京" in row)
        assert "2/80" in active
        assert sum(has_caret for _, has_caret in lines) == 1


@pytest.mark.asyncio
async def test_public_form_actions_and_confirmation_without_fields(monkeypatch) -> None:
    async def enter(sheet: ElicitationInteractiveSheet):
        resp = sheet.handle(KeyEvent("enter"))
        assert resp and resp.done
        return resp.result

    monkeypatch.setattr(standalone, "run_standalone_sheet", enter)
    schema = {"type": "object", "properties": {}}
    assert await form_dialog(schema, "Proceed?", "planner", "issues") == ("accept", {})

    async def disable(sheet: ElicitationInteractiveSheet):
        first = sheet.handle(KeyEvent("ctrl_x"))
        assert first and not first.done
        final = sheet.handle(KeyEvent("ctrl_x"))
        assert final and final.done
        return final.result

    monkeypatch.setattr(standalone, "run_standalone_sheet", disable)
    assert await ElicitationForm(schema, "Proceed?", "planner", "issues").run_async() == (
        "disable",
        None,
    )


@pytest.mark.parametrize(("cols", "rows"), [(36, 5), (40, 8), (72, 12), (100, 18)])
def test_long_question_has_readable_pages_above_a_stable_draft(cols: int, rows: int) -> None:
    sheet = _sheet({"properties": {"topic": {"title": "Topic", "description": "Short title"}}})
    lines = [f"Permission for project {i:02}" for i in range(19)]
    sheet.request.message = "\n".join(lines)
    sheet.handle(TextEvent("draft"))

    def visible() -> str:
        rendered = sheet.render(cols, rows)
        assert len(rendered) <= rows
        assert all(cell_len(t.plain.replace(CARET_SENTINEL, "")) < cols for t, _ in rendered)
        return "\n".join(t.plain for t, _ in rendered)

    first = visible()
    assert "PgDn" in first and first.index(lines[0]) < first.index("draft")
    if rows >= 12:
        assert first.index("draft") < first.index("Short title")
    seen = first
    for _ in lines:
        sheet.handle(KeyEvent("pagedown"))
        page = visible()
        if page == first:
            break
        assert "draft" in page
        seen += page
    assert all(line in seen for line in lines)
    sheet.handle(KeyEvent("pageup"))
    assert lines[-1] in visible()
    answer = sheet.handle(KeyEvent("enter"))
    assert answer and answer.result and answer.result.data == {"topic": "draft"}


def test_standalone_field_arrows_and_text_editing_are_distinct() -> None:
    sheet = _sheet({"properties": {"body": {"type": "string"}, "count": {"type": "integer"}}})
    parser = TerminalInputParser()
    original = sheet.request
    # Ctrl+J expands a short field. Up still navigates fields until Ctrl+T.
    for event in parser.feed(b"abc\nxyz\x1b[A12\x14\x1b[D3\x1b[Z\x1b[A!\x14"):
        sheet.handle(event)
    answer = sheet.handle(KeyEvent("enter"))
    assert answer and answer.result and answer.result.data == {"body": "abc!\nxyz", "count": 132}
    assert not original.fields[0].multiline


def test_nullable_named_choice_and_constrained_single_line_field() -> None:
    sheet = _sheet(
        {
            "properties": {
                "source": {
                    "oneOf": [{"const": "vcs", "title": "Version control"}, {"type": "null"}]
                },
                "path": {"type": "string", "maxLength": 256, "x-multiline": False},
            }
        }
    )
    for event in TerminalInputParser().feed(b"Version\ta\n\x1b\rb"):
        sheet.handle(event)
    assert not any(h.verb == "newline" for h in sheet.frame().hints)
    answer = sheet.handle(KeyEvent("enter"))
    assert answer and answer.result and answer.result.data == {"source": "vcs", "path": "ab"}


def test_line_edits_preserve_adjacent_draft_lines() -> None:
    sheet = _sheet({"properties": {"notes": {"default": "keep\nchange\nlast"}}})
    # Text navigation: move to the previous line, replace its first
    # characters, then remove the rest and join with the next line.
    for event in TerminalInputParser().feed(b"\x14\x1b[A\x15new \x0b\x0b\x01\x05!\x14"):
        sheet.handle(event)
    answer = sheet.handle(KeyEvent("enter"))
    assert answer and answer.result and answer.result.data == {"notes": "keep\nnew last!"}


@pytest.mark.parametrize("standalone", [False, True])
def test_optional_answers_round_trip_through_mcp_schema(standalone: bool) -> None:
    class Preferences(BaseModel):
        custom: bool | None = None
        tags: list[Literal["moderator", "guest"]] | None = Field(None, min_length=1)
        hours: int | None = Field(None, ge=1)
        comment: str | None = None
        track: Literal["stable", "beta"] | None = None
        notify: bool = False
        scopes: list[Literal["read", "write"]] = []
        retries: int = 0

    def submit(sheet: ElicitationInteractiveSheet) -> dict[str, Any]:
        answer = sheet.handle(KeyEvent("ctrl_s"))
        assert answer and answer.done and answer.result and answer.result.action == "accept"
        # Check which values an actual typed consumer received, before it
        # fills in its own defaults for unanswered optional questions.
        model = Preferences.model_validate(answer.result.data)
        return model.model_dump(exclude_unset=True)

    defaults = {"notify": False, "scopes": [], "retries": 0}
    schema = Preferences.model_json_schema()
    sheet = _sheet(schema, standalone=standalone)
    assert "not set" in sheet.frame().rows[0].meta
    assert submit(sheet) == defaults

    sheet = _sheet(schema, standalone=standalone)
    sheet.handle(TextEvent("n"))
    sheet.handle(KeyEvent("tab"))
    sheet.handle(KeyEvent("space"))
    assert submit(sheet) == {**defaults, "custom": False, "tags": ["moderator"]}

    # Clearing an explicit choice is different from supplying an empty
    # selection. minItems applies only to a supplied array.
    sheet = _sheet(schema, standalone=standalone)
    sheet.handle(KeyEvent("space"))
    sheet.handle(KeyEvent("backspace"))
    sheet.handle(KeyEvent("tab"))
    sheet.handle(KeyEvent("space"))
    sheet.handle(KeyEvent("space"))
    invalid = sheet.handle(KeyEvent("ctrl_s"))
    assert invalid and not invalid.done
    assert any("At least 1 selection" in row.meta for row in sheet.frame().rows)
    sheet.handle(KeyEvent("delete"))
    assert submit(sheet) == defaults


def test_optional_empty_selection_can_be_supplied_explicitly() -> None:
    sheet = _sheet({"properties": {"tags": {"type": "array", "items": {"enum": ["guest"]}}}})
    sheet.handle(KeyEvent("space"))
    sheet.handle(KeyEvent("space"))
    answer = sheet.handle(KeyEvent("ctrl_s"))
    assert answer and answer.result and answer.result.data == {"tags": []}
