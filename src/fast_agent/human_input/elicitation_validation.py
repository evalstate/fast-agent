"""MCP schema parsing and field validation shared by standalone forms and Live sheets."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal

from pydantic import AnyUrl, EmailStr, TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from fast_agent.utils.count_display import format_count

_EMAIL_ADAPTER: TypeAdapter[EmailStr] = TypeAdapter(EmailStr)
_URI_ADAPTER: TypeAdapter[AnyUrl] = TypeAdapter(AnyUrl)

_FORMAT_ERROR_MESSAGES: dict[str, str] = {
    "email": "Invalid email format",
    "uri": "Invalid URI format",
    "url": "Invalid URI format",
    "date": "Invalid date (use YYYY-MM-DD)",
    "date-time": "Invalid datetime (use ISO 8601)",
}


type _Choice = str | int | float | bool
type _Kind = Literal["string", "number", "integer", "boolean", "enum", "multi_enum"]


def choice_key(value: object) -> tuple[bool, _Choice] | None:
    """JSON booleans are distinct from 0 and 1, even in a set or list lookup."""
    if isinstance(value, (str, int, float)):
        return isinstance(value, bool), value
    return None


@dataclass(slots=True)
class ElicitationFieldSpec:
    """Normalized form field for MCP Elicitation."""

    name: str
    title: str
    kind: _Kind
    description: str = ""
    required: bool = False
    default: Any = None
    options: Sequence[tuple[_Choice, str]] = field(default_factory=list)
    minimum: int | float | None = None
    maximum: int | float | None = None
    format: str | None = None
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    min_items: int | None = None
    max_items: int | None = None
    multiline: bool = False
    allow_newlines: bool = True

    def __post_init__(self) -> None:
        if self.default is None or not self.options:
            return
        # Ignore stale schema defaults that the user cannot see or deselect.
        offered = {choice_key(value): value for value, _ in self.options}
        if self.kind == "enum":
            self.default = offered.get(choice_key(self.default))
        elif self.kind == "multi_enum":
            if not isinstance(self.default, (list, tuple)):
                self.default = None
            elif self.default:
                keys = dict.fromkeys(map(choice_key, self.default))
                self.default = [offered[k] for k in keys if k in offered] or None

    def option_index(self, value: object) -> int | None:
        key = choice_key(value)
        return next((i for i, (v, _) in enumerate(self.options) if choice_key(v) == key), None)


@dataclass(frozen=True, slots=True)
class FieldVerdict:
    """Result of validating one elicitation field value."""

    value: object | None
    error: str | None = None
    omit: bool = False


def _as_optional_int(raw: object) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    return None


def _as_optional_number(raw: object) -> int | float | None:
    if isinstance(raw, float) and math.isfinite(raw):
        return raw
    return _as_optional_int(raw)


def format_bound(value: int | float) -> str:
    """Show the exact limit used for validation, including large integer IDs."""
    return str(value).removesuffix(".0")


def _allows_newlines(prop: Mapping[str, Any]) -> bool:
    explicit = prop.get("x-multiline")
    if isinstance(explicit, bool):
        return explicit
    return str(prop.get("format") or "") not in _FORMAT_ERROR_MESSAGES


def _non_null_type(prop: Mapping[str, Any]) -> str:
    value = prop.get("type")
    if isinstance(value, list):
        value = next((item for item in value if item != "null"), None)
    return str(value or "string")


def is_multiline_field(raw_prop: Mapping[str, Any], default: Any = None) -> bool:
    """Return True when a JSON Schema string property should use multiline editing."""
    if _non_null_type(raw_prop) != "string" or not _allows_newlines(raw_prop):
        return False

    eff_default = raw_prop.get("default") if default is None else default
    if isinstance(eff_default, str) and "\n" in eff_default:
        return True

    if raw_prop.get("format") == "textarea" or raw_prop.get("x-multiline") is True:
        return True

    max_len = _as_optional_int(raw_prop.get("maxLength"))
    if max_len is None and isinstance(eff_default, str):
        max_len = len(eff_default)
    return max_len is not None and max_len > 100


def _unwrap_nullable(prop: Mapping[str, Any]) -> Mapping[str, Any]:
    """Retain constraints on the non-null branch of an Optional field."""
    for keyword in ("anyOf", "oneOf"):
        variants = prop.get(keyword)
        if isinstance(variants, list) and len(variants) == 2:
            branches = [v for v in variants if isinstance(v, Mapping) and v.get("type") != "null"]
            if (
                len(branches) == 1
                and "const" not in branches[0]
                and any(isinstance(v, Mapping) and v.get("type") == "null" for v in variants)
            ):
                return {**branches[0], **{k: v for k, v in prop.items() if k != keyword}}
    return prop


def _enum_labels(schema: Mapping[str, Any]) -> list[tuple[_Choice, str]]:
    values = schema.get("enum")
    names = schema.get("enumNames")
    if not isinstance(values, list):
        return []
    return [
        (value, str(names[i]) if isinstance(names, list) and i < len(names) else str(value))
        for i, value in enumerate(values)
        if isinstance(value, (str, int, float))
    ]


def _extract_enum_options(schema: Mapping[str, Any]) -> list[tuple[_Choice, str]]:
    """Preserve typed option values separately from the visible labels."""
    options = _enum_labels(schema)
    if options:
        return options
    for keyword in ("oneOf", "anyOf"):
        variants = schema.get(keyword)
        if not isinstance(variants, list):
            continue
        for item in variants:
            if not isinstance(item, Mapping):
                continue
            value = item.get("const")
            if isinstance(value, (str, int, float)):
                options.append((value, str(item.get("title") or value)))
            elif labels := _enum_labels(item):
                if len(labels) == 1 and item.get("title"):
                    labels = [(labels[0][0], str(item["title"]))]
                options.extend(labels)
        if options:
            break
    return options


def _parse_field(name: str, prop: Mapping[str, Any], *, required: bool) -> ElicitationFieldSpec:
    prop = _unwrap_nullable(prop)
    raw_type = _non_null_type(prop)
    items = prop.get("items") if raw_type == "array" else None
    item_schema = items if isinstance(items, Mapping) else {}
    options = _extract_enum_options(item_schema)
    kind: _Kind
    if options:
        kind = "multi_enum"
    elif options := _extract_enum_options(prop):
        kind = "enum"
    elif raw_type in ("integer", "number", "boolean"):
        kind = raw_type
    else:
        kind = "string"

    pattern = prop.get("pattern")
    fmt = prop.get("format")
    return ElicitationFieldSpec(
        name=name,
        title=str(prop.get("title") or name),
        kind=kind,
        description=str(prop.get("description") or ""),
        required=required,
        default=prop.get("default"),
        options=options,
        minimum=_as_optional_number(prop.get("minimum")),
        maximum=_as_optional_number(prop.get("maximum")),
        format=fmt if isinstance(fmt, str) and fmt else None,
        min_length=_as_optional_int(prop.get("minLength")) if kind == "string" else None,
        max_length=_as_optional_int(prop.get("maxLength")) if kind == "string" else None,
        pattern=pattern if kind == "string" and isinstance(pattern, str) and pattern else None,
        min_items=_as_optional_int(prop.get("minItems", item_schema.get("minItems"))),
        max_items=_as_optional_int(prop.get("maxItems", item_schema.get("maxItems"))),
        multiline=kind == "string" and is_multiline_field(prop),
        allow_newlines=kind == "string" and _allows_newlines(prop),
    )


def parse_elicitation_field_specs(
    schema: Mapping[str, Any] | None,
    *,
    default_prompt: str = "",
) -> list[ElicitationFieldSpec]:
    """Normalize an MCP form, a confirmation or a free-text question."""
    schema = schema or {}
    properties = schema.get("properties")
    if isinstance(properties, Mapping):
        raw_required = schema.get("required")
        required = {str(s) for s in raw_required} if isinstance(raw_required, list) else set()
        fields = [
            _parse_field(str(name), prop, required=str(name) in required)
            for name, prop in properties.items()
            if isinstance(prop, Mapping)
        ]
        # Explicitly empty properties request a confirmation.
        if fields or not properties:
            return fields
    return [
        ElicitationFieldSpec(
            name="response",
            title="Response",
            kind="string",
            description=default_prompt or str(schema.get("description") or ""),
            required=True,
        )
    ]


def _validate_format(fmt: str, text: str) -> str | None:
    stripped = text.strip()
    try:
        if fmt == "email":
            _EMAIL_ADAPTER.validate_python(stripped)
        elif fmt in ("uri", "url"):
            _URI_ADAPTER.validate_strings(stripped)
        elif fmt == "date":
            date.fromisoformat(stripped)
        elif fmt == "date-time":
            datetime.fromisoformat(stripped)
    except (PydanticValidationError, ValueError):
        return _FORMAT_ERROR_MESSAGES.get(fmt, f"Invalid {fmt} format")
    return None


def validate_field(spec: ElicitationFieldSpec, raw: object) -> FieldVerdict:
    """Validate and coerce one elicitation field value against ``spec``."""
    # None means no answer. False and [] are explicit answers and must
    # still be validated, including array length constraints.
    if raw is None and not spec.required:
        return FieldVerdict(None, omit=True)

    if spec.kind == "boolean":
        if isinstance(raw, bool):
            return FieldVerdict(raw)
        if raw is None:
            return FieldVerdict(False)
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("true", "yes", "1", "t", "y"):
                return FieldVerdict(True)
            if low in ("false", "no", "0", "f", "n", ""):
                return FieldVerdict(False)
        return FieldVerdict(bool(raw))

    if spec.kind == "multi_enum":
        if raw is None:
            selected: list[Any] = []
        elif isinstance(raw, (list, tuple, set)):
            selected = list(raw)
        else:
            return FieldVerdict(None, error="Invalid selection list")

        if spec.options:
            valid_vals = {choice_key(value) for value, _ in spec.options}
            for item in selected:
                if choice_key(item) not in valid_vals:
                    return FieldVerdict(None, error=f"Invalid option: {item}")

        count = len(selected)
        if spec.required and count == 0:
            return FieldVerdict(None, error="At least 1 selection required")

        if spec.min_items is not None and count < spec.min_items:
            if spec.min_items == 1:
                return FieldVerdict(None, error="At least 1 selection required")
            return FieldVerdict(None, error=f"At least {spec.min_items} selections required")

        if spec.max_items is not None and count > spec.max_items:
            if spec.max_items == 1:
                return FieldVerdict(None, error="Only 1 selection allowed")
            return FieldVerdict(None, error=f"Maximum {spec.max_items} selections allowed")

        return FieldVerdict(selected)

    if spec.kind == "enum":
        if spec.option_index(raw) is not None:
            return FieldVerdict(raw)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if spec.required:
                return FieldVerdict(None, error="Selection is required")
            return FieldVerdict(None, omit=True)
        if spec.options:
            return FieldVerdict(None, error="Select a valid option")
        return FieldVerdict(raw)

    if spec.kind in ("integer", "number"):
        text = "" if raw is None else str(raw).strip()
        if not text:
            if spec.required:
                return FieldVerdict(None, error="Value is required")
            return FieldVerdict(None, omit=True)
        try:
            value = int(text) if spec.kind == "integer" else float(text)
        except ValueError:
            return FieldVerdict(None, error=f"Invalid {spec.kind}")
        if isinstance(value, float) and not math.isfinite(value):
            return FieldVerdict(None, error="Invalid number")
        if spec.minimum is not None and value < spec.minimum:
            return FieldVerdict(None, error=f"Must be ≥ {format_bound(spec.minimum)}")
        if spec.maximum is not None and value > spec.maximum:
            return FieldVerdict(None, error=f"Must be ≤ {format_bound(spec.maximum)}")
        return FieldVerdict(value)

    # string
    text = "" if raw is None else str(raw)
    if spec.format in _FORMAT_ERROR_MESSAGES:
        text = text.strip()
    if not text.strip():
        if spec.required:
            return FieldVerdict(None, error="Value is required")
        return FieldVerdict(None, omit=True)

    if spec.min_length is not None and len(text) < spec.min_length:
        needed = spec.min_length - len(text)
        return FieldVerdict(None, error=f"Need {format_count(needed, 'more char')}")

    if spec.max_length is not None and len(text) > spec.max_length:
        excess = len(text) - spec.max_length
        return FieldVerdict(None, error=f"Too long by {format_count(excess, 'char')}")

    if spec.pattern:
        try:
            compiled = re.compile(spec.pattern, re.DOTALL)
        except re.error:
            compiled = None
        if compiled is not None and compiled.fullmatch(text) is None:
            return FieldVerdict(None, error=f"Must match pattern '{spec.pattern}'")

    if spec.format:
        fmt_err = _validate_format(spec.format, text)
        if fmt_err is not None:
            return FieldVerdict(None, error=fmt_err)

    return FieldVerdict(text)


__all__ = [
    "ElicitationFieldSpec",
    "FieldVerdict",
    "is_multiline_field",
    "parse_elicitation_field_specs",
    "validate_field",
]
