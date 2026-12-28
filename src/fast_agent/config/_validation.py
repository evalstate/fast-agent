"""Shared validation and dictionary normalization helpers for configuration models."""

import re
from typing import Any, Final

from fast_agent.utils.action_normalization import normalize_action_token
from fast_agent.utils.text import strip_casefold


def _parse_duration_seconds(value: str) -> int:
    """Parse simple duration strings like '30s', '2m', '1h' into seconds."""
    pattern = re.compile(r"^\s*(\d+)\s*([smhd]?)\s*$", re.IGNORECASE)
    match = pattern.match(value)
    if not match:
        raise ValueError("Expected duration in seconds (e.g. 30, '45s', '2m').")
    amount = int(match.group(1))
    unit = strip_casefold(match.group(2))
    multiplier = {
        "": 1,
        "s": 1,
        "m": 60,
        "h": 3600,
        "d": 86400,
    }.get(unit)
    if multiplier is None:
        raise ValueError("Duration unit must be one of s, m, h, or d.")
    return amount * multiplier


def _normalized_config_token(value: str) -> tuple[str, str]:
    stripped = value.strip()
    return stripped, normalize_action_token(stripped)


def _has_nonblank(value: Any) -> bool:
    return value is not None and bool(str(value).strip())


def _reject_bool_integer_field(value: Any, *, field_name: str) -> Any:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer.")
    return value


def _reject_bool_number_field(value: Any, *, field_name: str) -> Any:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be a number.")
    return value


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries, preserving nested structures."""
    merged = base.copy()
    for key, value in update.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            existing = merged[key]
            if isinstance(existing, dict):
                merged[key] = deep_merge(existing, value)
            else:
                merged[key] = value
        else:
            merged[key] = value
    return merged


_PROVIDER_SECTION_ALIASES: Final[dict[str, str]] = {
    "tencent-eval": "tencent_eval",
}


def _normalize_provider_section_aliases(values: Any) -> Any:
    """Normalize aliased provider section names and merge mixed spellings."""
    if not isinstance(values, dict):
        return values

    if not any(alias in values for alias in _PROVIDER_SECTION_ALIASES):
        return values

    normalized: dict[str, Any] = {}
    for key, value in values.items():
        target = _PROVIDER_SECTION_ALIASES.get(key, key)
        if target in normalized:
            existing = normalized[target]
            if isinstance(existing, dict) and isinstance(value, dict):
                normalized[target] = deep_merge(existing, value)
            elif value is not None:
                normalized[target] = value
        else:
            normalized[target] = value
    return normalized
