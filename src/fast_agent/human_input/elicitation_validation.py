"""Toolkit-neutral MCP Elicitation schema parsing and field validation.

Shared single source of truth for Old TUI validators and live bottom sheets.
Zero Textual, prompt_toolkit, or ``fast_agent.ui.live`` imports.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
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


@dataclass(slots=True)
class ElicitationFieldSpec:
    """Normalized form field for MCP Elicitation."""

    name: str
    title: str
    kind: Literal["string", "number", "integer", "boolean", "enum", "multi_enum"]
    description: str = ""
    required: bool = False
    default: Any = None
    options: list[tuple[str, str]] = field(default_factory=list)
    minimum: float | None = None
    maximum: float | None = None
    format: str | None = None
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    min_items: int | None = None
    max_items: int | None = None
    multiline: bool = False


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


def _as_optional_float(raw: object) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if math.isfinite(val):
            return val
    return None


def is_multiline_field(raw_prop: Mapping[str, Any], default: Any = None) -> bool:
    """Return True when a JSON Schema string property should use multiline editing."""
    raw_type = raw_prop.get("type")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        prop_type = str(non_null[0]) if non_null else "string"
    elif raw_type is not None:
        prop_type = str(raw_type)
    else:
        prop_type = "string"

    if prop_type not in ("", "string"):
        return False

    eff_default = raw_prop.get("default") if default is None else default
    if isinstance(eff_default, str) and "\n" in eff_default:
        return True

    if raw_prop.get("format") == "textarea":
        return True

    max_len = _as_optional_int(raw_prop.get("maxLength"))
    if max_len is not None and max_len > 100:
        return True

    return False


def _extract_enum_options(schema: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Extract ``(value, label)`` pairs from enum / oneOf / anyOf JSON Schema definitions."""
    raw_enum = schema.get("enum")
    if isinstance(raw_enum, list) and raw_enum:
        enum_names = schema.get("enumNames")
        options: list[tuple[str, str]] = []
        for idx, value in enumerate(raw_enum):
            val_str = str(value)
            if isinstance(enum_names, list) and idx < len(enum_names):
                label = str(enum_names[idx])
            else:
                label = val_str
            options.append((val_str, label))
        return options

    for combinator in ("oneOf", "anyOf"):
        variants = schema.get(combinator)
        if not isinstance(variants, list) or not variants:
            continue
        options = []
        for entry in variants:
            if not isinstance(entry, Mapping):
                continue
            if "const" in entry:
                val_str = str(entry["const"])
                label = str(entry.get("title") or val_str)
                options.append((val_str, label))
            elif isinstance(entry.get("enum"), list) and len(entry["enum"]) == 1:
                val_str = str(entry["enum"][0])
                label = str(entry.get("title") or val_str)
                options.append((val_str, label))
        if options:
            return options

    return []


def parse_elicitation_field_specs(
    schema: Mapping[str, Any] | None,
    *,
    default_prompt: str = "",
) -> list[ElicitationFieldSpec]:
    """Convert an MCP Elicitation JSON Schema into normalized ``ElicitationFieldSpec`` items."""
    if schema is None:
        return [
            ElicitationFieldSpec(
                name="response",
                title="Response",
                kind="string",
                description=default_prompt,
                required=True,
            )
        ]

    properties = schema.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        return [
            ElicitationFieldSpec(
                name="response",
                title="Response",
                kind="string",
                description=default_prompt or str(schema.get("description") or ""),
                required=True,
            )
        ]

    raw_required = schema.get("required")
    required_set: set[str] = (
        {str(name) for name in raw_required} if isinstance(raw_required, list) else set()
    )

    fields: list[ElicitationFieldSpec] = []
    for prop_name, raw_prop in properties.items():
        if not isinstance(raw_prop, Mapping):
            continue
        name = str(prop_name)
        title = str(raw_prop.get("title") or name)
        description = str(raw_prop.get("description") or "")
        is_required = name in required_set
        default = raw_prop.get("default")
        minimum = _as_optional_float(raw_prop.get("minimum"))
        maximum = _as_optional_float(raw_prop.get("maximum"))
        min_length = _as_optional_int(raw_prop.get("minLength"))
        max_length = _as_optional_int(raw_prop.get("maxLength"))
        pattern_raw = raw_prop.get("pattern")
        pattern = str(pattern_raw) if isinstance(pattern_raw, str) and pattern_raw else None
        fmt_raw = raw_prop.get("format")
        fmt = str(fmt_raw) if isinstance(fmt_raw, str) and fmt_raw else None

        raw_type = raw_prop.get("type")
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            prop_type = str(non_null[0]) if non_null else "string"
        else:
            prop_type = str(raw_type or "")

        options = _extract_enum_options(raw_prop)
        if prop_type == "array":
            items = raw_prop.get("items")
            item_options = _extract_enum_options(items) if isinstance(items, Mapping) else []
            min_items = _as_optional_int(raw_prop.get("minItems"))
            max_items = _as_optional_int(raw_prop.get("maxItems"))
            if isinstance(items, Mapping):
                if min_items is None:
                    min_items = _as_optional_int(items.get("minItems"))
                if max_items is None:
                    max_items = _as_optional_int(items.get("maxItems"))
            if item_options:
                fields.append(
                    ElicitationFieldSpec(
                        name=name,
                        title=title,
                        kind="multi_enum",
                        description=description,
                        required=is_required,
                        default=default,
                        options=item_options,
                        minimum=minimum,
                        maximum=maximum,
                        format=fmt,
                        min_items=min_items,
                        max_items=max_items,
                    )
                )
                continue

        if options:
            fields.append(
                ElicitationFieldSpec(
                    name=name,
                    title=title,
                    kind="enum",
                    description=description,
                    required=is_required,
                    default=default,
                    options=options,
                    minimum=minimum,
                    maximum=maximum,
                    format=fmt,
                )
            )
            continue

        kind: Literal["string", "number", "integer", "boolean"]
        if prop_type == "boolean":
            kind = "boolean"
        elif prop_type == "integer":
            kind = "integer"
        elif prop_type == "number":
            kind = "number"
        else:
            kind = "string"

        fields.append(
            ElicitationFieldSpec(
                name=name,
                title=title,
                kind=kind,
                description=description,
                required=is_required,
                default=default,
                options=[],
                minimum=minimum,
                maximum=maximum,
                format=fmt,
                min_length=min_length if kind == "string" else None,
                max_length=max_length if kind == "string" else None,
                pattern=pattern if kind == "string" else None,
                multiline=is_multiline_field(raw_prop, default) if kind == "string" else False,
            )
        )

    if not fields:
        return [
            ElicitationFieldSpec(
                name="response",
                title="Response",
                kind="string",
                description=default_prompt,
                required=True,
            )
        ]

    return fields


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
            selected: list[str] = []
        elif isinstance(raw, (list, tuple, set)):
            selected = [str(v) for v in raw]
        else:
            return FieldVerdict(None, error="Invalid selection list")

        if spec.options:
            valid_vals = {opt[0] for opt in spec.options}
            for item in selected:
                if item not in valid_vals:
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
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if spec.required:
                return FieldVerdict(None, error="Selection is required")
            return FieldVerdict(None, omit=True)
        val = str(raw)
        if spec.options:
            valid_vals = {opt[0] for opt in spec.options}
            if val not in valid_vals:
                return FieldVerdict(None, error="Select a valid option")
        return FieldVerdict(val)

    if spec.kind == "integer":
        if isinstance(raw, bool):
            return FieldVerdict(None, error="Invalid integer")
        if isinstance(raw, int):
            int_val = raw
        else:
            text = "" if raw is None else str(raw).strip()
            if not text:
                if spec.required:
                    return FieldVerdict(None, error="Value is required")
                return FieldVerdict(None, omit=True)
            try:
                int_val = int(text)
            except ValueError:
                return FieldVerdict(None, error="Invalid integer")

        if spec.minimum is not None and int_val < spec.minimum:
            return FieldVerdict(None, error=f"Must be ≥ {spec.minimum:g}")
        if spec.maximum is not None and int_val > spec.maximum:
            return FieldVerdict(None, error=f"Must be ≤ {spec.maximum:g}")
        return FieldVerdict(int_val)

    if spec.kind == "number":
        if isinstance(raw, bool):
            return FieldVerdict(None, error="Invalid number")
        if isinstance(raw, (int, float)):
            num_val = float(raw)
        else:
            text = "" if raw is None else str(raw).strip()
            if not text:
                if spec.required:
                    return FieldVerdict(None, error="Value is required")
                return FieldVerdict(None, omit=True)
            try:
                num_val = float(text)
            except ValueError:
                return FieldVerdict(None, error="Invalid number")

        if not math.isfinite(num_val):
            return FieldVerdict(None, error="Invalid number")
        if spec.minimum is not None and num_val < spec.minimum:
            return FieldVerdict(None, error=f"Must be ≥ {spec.minimum:g}")
        if spec.maximum is not None and num_val > spec.maximum:
            return FieldVerdict(None, error=f"Must be ≤ {spec.maximum:g}")
        return FieldVerdict(num_val)

    # string
    text = "" if raw is None else str(raw)
    if text == "":
        if spec.required:
            return FieldVerdict(None, error="Value is required")
        return FieldVerdict(None, omit=True)

    if spec.required and not text.strip():
        return FieldVerdict(None, error="Value is required")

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
