"""Zero-network pricing of canonical usage from a rule catalog.

The catalog format (``fast-agent.pricing/v1``) and rule semantics are shared with the
``usage-tracker`` plugin, whose updater may drop a newer catalog under
``~/.fast-agent/usage``. Nothing here performs I/O beyond ``stat`` and reading a
changed catalog file.
"""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from fast_agent.llm.usage_tracking import TurnUsage

type CostStatus = Literal["priced", "partial", "unpriced", "free"]
type AttemptCostStatus = Literal["priced", "unpriced", "free"]

CATALOG_SCHEMA = "fast-agent.pricing/v1"
CATALOG_FILENAME = "pricing_catalog.json"
BUNDLED_CATALOG_PATH = Path(__file__).resolve().parent.parent / "resources" / CATALOG_FILENAME
PROVIDER_PRICING_VERSION = "provider"
"""``pricing_version`` recorded when the provider reported the call's cost itself."""

SUBSCRIPTION_PROVIDERS = frozenset({"copilot", "codexresponses"})
"""Flat-rate providers: catalog prices are list-price equivalents, not bills."""
LOCAL_PROVIDERS = frozenset({"ollama", "llamacpp", "vllm", "lmstudio"})
"""Providers that run on the user's own hardware and never bill per token."""

_SUBSCRIPTION_MODEL_PREFIXES = ("copilot.", "codexresponses.")
_TOKENS_PER_MILLION = 1_000_000
_UTC_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


# --------------------------------------------------------------------------- catalog model


@dataclass(frozen=True, slots=True)
class Rates:
    """USD per million tokens."""

    input: float
    cached_input: float
    output: float
    cache_write: float | None = None
    cache_write_1h: float | None = None
    cache_write_12h: float | None = None

    @property
    def is_free(self) -> bool:
        return not any(
            (
                self.input,
                self.cached_input,
                self.output,
                self.cache_write,
                self.cache_write_1h,
                self.cache_write_12h,
            )
        )


@dataclass(frozen=True, slots=True)
class _CacheWritePartitions:
    standard: int
    one_hour: int = 0
    twelve_hour: int = 0


@dataclass(frozen=True, slots=True)
class _ModelMatcher:
    values: frozenset[str]
    path_suffix: bool = False
    strip_prefixes: tuple[str, ...] = ()
    strip_after: str | None = None

    def matches(self, model: str) -> bool:
        candidate = model.casefold()
        if self.strip_after is not None:
            candidate = candidate.partition(self.strip_after)[0]
        for prefix in self.strip_prefixes:
            candidate = candidate.removeprefix(prefix)
        return candidate in self.values or (
            self.path_suffix and any(candidate.endswith(f"/{value}") for value in self.values)
        )


@dataclass(frozen=True, slots=True)
class _UtcTimeRange:
    start: int
    until: int

    def matches(self, second: int) -> bool:
        if self.start < self.until:
            return self.start <= second < self.until
        return second >= self.start or second < self.until


@dataclass(frozen=True, slots=True)
class _PricingRule:
    id: str
    model: _ModelMatcher
    rates: Rates
    providers: frozenset[str] | None = None
    upstream_providers: frozenset[str] | None = None
    service_tiers: frozenset[str] | None = None
    prompt_min: int = 0
    prompt_max: int | None = None
    effective_from: float | None = None
    effective_until: float | None = None
    utc_weekdays: frozenset[str] | None = None
    utc_time_ranges: tuple[_UtcTimeRange, ...] | None = None

    @property
    def specificity(self) -> tuple[int, ...]:
        return (
            int(self.providers is not None) + int(self.upstream_providers is not None),
            int(self.upstream_providers is not None),
            int(self.providers is not None),
            int(self.service_tiers is not None),
            int(self.prompt_min > 0) + int(self.prompt_max is not None),
            int(self.effective_from is not None) + int(self.effective_until is not None),
            int(self.utc_time_ranges is not None) + int(self.utc_weekdays is not None),
            int(not self.model.path_suffix),
        )

    def matches(
        self,
        turn: TurnUsage,
        *,
        model: str,
        provider: str,
        tier: str,
        ignore_provider: bool = False,
    ) -> bool:
        prompt_total = turn.prompt.total
        if prompt_total is None or not self.model.matches(model):
            return False
        if not ignore_provider and self.providers is not None and provider not in self.providers:
            return False
        if self.upstream_providers is not None and (
            turn.upstream_provider is None
            or turn.upstream_provider.casefold() not in self.upstream_providers
        ):
            return False
        if self.service_tiers is not None and tier not in self.service_tiers:
            return False
        if prompt_total < self.prompt_min:
            return False
        if self.prompt_max is not None and prompt_total > self.prompt_max:
            return False
        if turn.timestamp is None:
            # Only timeless rates can be applied to an undated historical request.
            return (
                self.effective_from is None
                and self.effective_until is None
                and self.utc_weekdays is None
                and self.utc_time_ranges is None
            )
        if self.effective_from is not None and turn.timestamp < self.effective_from:
            return False
        if self.effective_until is not None and turn.timestamp >= self.effective_until:
            return False
        if self.utc_weekdays is None and self.utc_time_ranges is None:
            return True
        instant = datetime.fromtimestamp(turn.timestamp, UTC)
        if (
            self.utc_weekdays is not None
            and _UTC_WEEKDAYS[instant.weekday()] not in self.utc_weekdays
        ):
            return False
        if self.utc_time_ranges is None:
            return True
        second = instant.hour * 3600 + instant.minute * 60 + instant.second
        return any(time_range.matches(second) for time_range in self.utc_time_ranges)


@dataclass(frozen=True, slots=True)
class PricingCatalog:
    catalog_version: str
    rules: tuple[_PricingRule, ...]

    def resolve(self, turn: TurnUsage) -> Rates | None:
        """Rates of the single most specific matching rule; ``None`` if none or ambiguous."""
        provider = provider_name(turn)
        tier = normalized_service_tier(turn)
        models = [turn.model]
        if provider in SUBSCRIPTION_PROVIDERS:
            folded = turn.model.casefold()
            models.extend(
                folded.removeprefix(prefix)
                for prefix in _SUBSCRIPTION_MODEL_PREFIXES
                if folded.startswith(prefix)
            )
        if provider in SUBSCRIPTION_PROVIDERS:
            for base_m in list(models):
                folded_m = base_m.casefold()
                if folded_m.startswith("claude-") and "." in folded_m:
                    dash_m = folded_m.replace(".", "-")
                    if dash_m not in models:
                        models.append(dash_m)
        for ignore_provider in (False, True) if provider in SUBSCRIPTION_PROVIDERS else (False,):
            for model in models:
                matches = [
                    rule
                    for rule in self.rules
                    if rule.matches(
                        turn,
                        model=model,
                        provider=provider,
                        tier=tier,
                        ignore_provider=ignore_provider,
                    )
                ]
                if not matches:
                    continue
                best_specificity = max(rule.specificity for rule in matches)
                best = [rule for rule in matches if rule.specificity == best_specificity]
                # An ambiguous catalog must not guess a price.
                return best[0].rates if len(best) == 1 else None
        return None


def provider_name(turn: TurnUsage) -> str:
    """Casefolded provider config name."""
    provider = turn.provider
    if isinstance(provider, str):
        return provider.casefold()
    return provider.config_name.casefold()


def normalized_service_tier(turn: TurnUsage) -> str:
    """Pricing tier (``standard``, ``fast``, ``batch``, ...)."""
    raw_usage = turn.raw_usage
    if isinstance(raw_usage, dict) and raw_usage.get("speed") == "fast":
        return "fast"
    provider = provider_name(turn)
    tier = turn.service_tier
    if (
        provider == "codexresponses"
        and tier in (None, "default", "standard")
        and turn.requested_service_tier not in (None, "default", "standard")
    ):
        tier = turn.requested_service_tier
    elif tier is None:
        tier = turn.requested_service_tier
    if tier is None or tier in ("default", "standard"):
        return "standard"
    normalized = tier.casefold()
    if normalized == "priority" and provider in {"codexresponses", "openai", "responses"}:
        return "fast"
    return normalized


# --------------------------------------------------------------------------- catalog parsing


def _require_object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object")
    return {str(key): item for key, item in value.items()}


def _check_keys(value: dict[str, object], allowed: set[str], label: str) -> None:
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"{label} has unknown fields: {', '.join(sorted(unknown))}")


def _require_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _string_set(value: object, label: str) -> frozenset[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    return frozenset(_require_string(item, label).casefold() for item in value)


def _optional_string_set(value: object, label: str) -> frozenset[str] | None:
    return None if value is None else _string_set(value, label)


def _token_limit(value: object, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer or null")
    return value


def _utc_second(value: object, label: str) -> int:
    text = _require_string(value, label)
    try:
        parsed = datetime.strptime(text, "%H:%M").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ValueError(f"{label} must use HH:MM") from exc
    return parsed.hour * 3600 + parsed.minute * 60


def _utc_time_ranges(value: object, label: str) -> tuple[_UtcTimeRange, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    ranges: list[_UtcTimeRange] = []
    for index, item in enumerate(value):
        item_label = f"{label}[{index}]"
        payload = _require_object(item, item_label)
        _check_keys(payload, {"from", "until"}, item_label)
        start = _utc_second(payload.get("from"), f"{item_label}.from")
        until = _utc_second(payload.get("until"), f"{item_label}.until")
        if start == until:
            raise ValueError(f"{item_label} must not span a full day")
        ranges.append(_UtcTimeRange(start=start, until=until))
    return tuple(ranges)


def _rate(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{label} must be a non-negative number")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a non-negative number") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{label} must be a non-negative finite number")
    return parsed


def _optional_rate(value: object, label: str) -> float | None:
    return None if value is None else _rate(value, label)


def _effective_time(value: object, label: str) -> float | None:
    if value is None:
        return None
    text = _require_string(value, label)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.timestamp()


def _parse_model_matcher(value: object, label: str) -> _ModelMatcher:
    payload = _require_object(value, label)
    _check_keys(payload, {"values", "path_suffix", "strip_prefixes", "strip_after"}, label)
    strip_after = payload.get("strip_after")
    if strip_after is not None:
        strip_after = _require_string(strip_after, f"{label}.strip_after")
    path_suffix = payload.get("path_suffix", False)
    if not isinstance(path_suffix, bool):
        raise ValueError(f"{label}.path_suffix must be a boolean")
    strip_prefixes = payload.get("strip_prefixes", [])
    if not isinstance(strip_prefixes, list):
        raise ValueError(f"{label}.strip_prefixes must be a list")
    return _ModelMatcher(
        values=_string_set(payload.get("values"), f"{label}.values"),
        path_suffix=path_suffix,
        strip_prefixes=tuple(
            _require_string(prefix, f"{label}.strip_prefixes").casefold()
            for prefix in strip_prefixes
        ),
        strip_after=strip_after,
    )


def _parse_rates(value: object, label: str) -> Rates:
    payload = _require_object(value, label)
    _check_keys(
        payload,
        {"input", "cache_read", "cache_write", "cache_write_1h", "cache_write_12h", "output"},
        label,
    )
    for required in ("input", "cache_read", "output"):
        if required not in payload:
            raise ValueError(f"{label}.{required} is required")
    cache_write = payload.get("cache_write")
    for name in ("cache_write_1h", "cache_write_12h"):
        if payload.get(name) is not None and cache_write is None:
            raise ValueError(f"{label}.{name} requires cache_write")
    return Rates(
        input=_rate(payload["input"], f"{label}.input"),
        cached_input=_rate(payload["cache_read"], f"{label}.cache_read"),
        output=_rate(payload["output"], f"{label}.output"),
        cache_write=_optional_rate(cache_write, f"{label}.cache_write"),
        cache_write_1h=_optional_rate(payload.get("cache_write_1h"), f"{label}.cache_write_1h"),
        cache_write_12h=_optional_rate(payload.get("cache_write_12h"), f"{label}.cache_write_12h"),
    )


def _parse_rule(value: object, index: int) -> _PricingRule:
    label = f"rules[{index}]"
    payload = _require_object(value, label)
    _check_keys(payload, {"id", "match", "prompt_tokens", "context", "effective", "rates"}, label)
    match = _require_object(payload.get("match"), f"{label}.match")
    _check_keys(
        match,
        {
            "model",
            "providers",
            "upstream_providers",
            "service_tiers",
            "utc_time_ranges",
            "utc_weekdays",
        },
        f"{label}.match",
    )
    prompt = _require_object(payload.get("prompt_tokens", {}), f"{label}.prompt_tokens")
    _check_keys(prompt, {"minimum", "maximum"}, f"{label}.prompt_tokens")
    prompt_min = _token_limit(prompt.get("minimum", 0), f"{label}.prompt_tokens.minimum") or 0
    prompt_max = _token_limit(prompt.get("maximum"), f"{label}.prompt_tokens.maximum")
    if prompt_max is not None and prompt_min > prompt_max:
        raise ValueError(f"{label}.prompt_tokens minimum exceeds maximum")
    effective = _require_object(payload.get("effective", {}), f"{label}.effective")
    _check_keys(effective, {"from", "until"}, f"{label}.effective")
    effective_from = _effective_time(effective.get("from"), f"{label}.effective.from")
    effective_until = _effective_time(effective.get("until"), f"{label}.effective.until")
    if (
        effective_from is not None
        and effective_until is not None
        and effective_from >= effective_until
    ):
        raise ValueError(f"{label}.effective from must precede until")
    providers = _optional_string_set(match.get("providers"), f"{label}.match.providers")
    upstream_providers = _optional_string_set(
        match.get("upstream_providers"), f"{label}.match.upstream_providers"
    )
    if upstream_providers is not None and providers is None:
        raise ValueError(f"{label}.match.upstream_providers requires match.providers")
    weekdays = _optional_string_set(match.get("utc_weekdays"), f"{label}.match.utc_weekdays")
    if weekdays is not None and not weekdays.issubset(_UTC_WEEKDAYS):
        raise ValueError(f"{label}.match.utc_weekdays must contain UTC weekdays")
    return _PricingRule(
        id=_require_string(payload.get("id"), f"{label}.id"),
        model=_parse_model_matcher(match.get("model"), f"{label}.match.model"),
        rates=_parse_rates(payload.get("rates"), f"{label}.rates"),
        providers=providers,
        upstream_providers=upstream_providers,
        service_tiers=_optional_string_set(
            match.get("service_tiers"), f"{label}.match.service_tiers"
        ),
        prompt_min=prompt_min,
        prompt_max=prompt_max,
        effective_from=effective_from,
        effective_until=effective_until,
        utc_weekdays=weekdays,
        utc_time_ranges=_utc_time_ranges(
            match.get("utc_time_ranges"), f"{label}.match.utc_time_ranges"
        ),
    )


def parse_catalog(payload: object) -> PricingCatalog:
    """Validate a ``fast-agent.pricing/v1`` payload; raises ``ValueError`` when invalid."""
    root = _require_object(payload, "catalog")
    _check_keys(
        root,
        {"schema", "catalog_version", "currency", "unit", "rules", "min_plugin_version"},
        "catalog",
    )
    if root.get("schema") != CATALOG_SCHEMA:
        raise ValueError(f"catalog.schema must be {CATALOG_SCHEMA}")
    if root.get("currency") != "USD":
        raise ValueError("catalog.currency must be USD")
    if root.get("unit") != "usd_per_million_tokens":
        raise ValueError("catalog.unit must be usd_per_million_tokens")
    rules_payload = root.get("rules")
    if not isinstance(rules_payload, list) or not rules_payload:
        raise ValueError("catalog.rules must be a non-empty list")
    rules = tuple(_parse_rule(rule, index) for index, rule in enumerate(rules_payload))
    if len({rule.id for rule in rules}) != len(rules):
        raise ValueError("catalog rule IDs must be unique")
    return PricingCatalog(
        catalog_version=_require_string(root.get("catalog_version"), "catalog.catalog_version"),
        rules=rules,
    )


# --------------------------------------------------------------------------- catalog loading

type _FileKey = tuple[int, int]
_catalog_cache: dict[Path, tuple[_FileKey, PricingCatalog | None]] = {}
_catalog_cache_lock = threading.Lock()


def load_catalog(path: Path) -> PricingCatalog | None:
    """Parsed catalog at ``path``, memoised by ``(mtime_ns, size)``.

    Missing, unreadable, or invalid catalogs yield ``None``.
    """
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (stat.st_mtime_ns, stat.st_size)
    with _catalog_cache_lock:
        entry = _catalog_cache.get(path)
        if entry is not None and entry[0] == key:
            return entry[1]
    catalog: PricingCatalog | None
    try:
        catalog = parse_catalog(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, UnicodeDecodeError):
        catalog = None
    with _catalog_cache_lock:
        _catalog_cache[path] = (key, catalog)
    return catalog


def catalog_override_paths() -> tuple[Path, Path]:
    """``(user override, usage-tracker updater download)``."""
    root = Path.home() / ".fast-agent"
    return root / CATALOG_FILENAME, root / "usage" / CATALOG_FILENAME


def _version_key(version: str) -> tuple[int, ...] | None:
    parts = [part for part in re.split(r"[^0-9A-Za-z]+", version.strip()) if part]
    if not parts or not all(part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def _is_newer(left: str, right: str) -> bool:
    left_key, right_key = _version_key(left), _version_key(right)
    if left_key is None or right_key is None:
        return left > right
    width = max(len(left_key), len(right_key))
    return left_key + (0,) * (width - len(left_key)) > right_key + (0,) * (width - len(right_key))


def active_catalog() -> PricingCatalog:
    """The catalog in effect.

    A valid ``~/.fast-agent/pricing_catalog.json`` always wins (it is the user's
    explicit override). The updater's download under ``~/.fast-agent/usage`` is used
    only when newer than the bundled catalog, so a stale download never shadows a
    fast-agent upgrade.
    """
    bundled = load_catalog(BUNDLED_CATALOG_PATH)
    try:
        user_path, updater_path = catalog_override_paths()
    except RuntimeError:  # no resolvable home directory
        user_path = updater_path = None
    if user_path is not None and (user := load_catalog(user_path)) is not None:
        return user
    if updater_path is not None and (downloaded := load_catalog(updater_path)) is not None:
        if bundled is None or _is_newer(downloaded.catalog_version, bundled.catalog_version):
            return downloaded
    if bundled is None:
        raise RuntimeError(f"Bundled pricing catalog is invalid: {BUNDLED_CATALOG_PATH}")
    return bundled


# --------------------------------------------------------------------------- cache writes


def _cache_write_partitions(turn: TurnUsage, total: int) -> _CacheWritePartitions | None:
    """Split cache writes by lifetime from ``raw_usage``; ``None`` when unusable."""
    raw_usage = turn.raw_usage
    if not isinstance(raw_usage, dict):
        return _CacheWritePartitions(total)

    # Responses uses input_tokens_details; Chat-compatible usage may preserve the same
    # accounting under prompt_tokens_details.
    ttl_details: list[object] = []
    for name in ("input_tokens_details", "prompt_tokens_details"):
        details = raw_usage.get(name)
        if isinstance(details, dict):
            value = details.get("cache_write_tokens_details")
            if value is not None:  # SDK snapshots include null for an omitted field
                ttl_details.append(value)
    if ttl_details:
        if len(ttl_details) != 1 or "cache_creation" in raw_usage:
            # Do not choose between two competing lifetime accounting schemes.
            return None
        return _openai_cache_write_partitions(ttl_details[0], total)

    # Anthropic 5m/1h, with aggregate-only fallback for absent or incomplete details.
    if total == 0:
        return _CacheWritePartitions(0)
    cache_creation = raw_usage.get("cache_creation")
    if not isinstance(cache_creation, dict):
        return _CacheWritePartitions(total)
    short = cache_creation.get("ephemeral_5m_input_tokens")
    long = cache_creation.get("ephemeral_1h_input_tokens")
    if (
        not isinstance(short, int)
        or not isinstance(long, int)
        or isinstance(short, bool)
        or isinstance(long, bool)
        or short < 0
        or long < 0
        or short + long != total
    ):
        return _CacheWritePartitions(total)
    return _CacheWritePartitions(short, one_hour=long)


def _openai_cache_write_partitions(value: object, total: int) -> _CacheWritePartitions | None:
    # Both fields are required by OpenAI's accounting contract; unknown lifetime
    # fields are not safe to price using the default tariff either.
    if not isinstance(value, dict) or value.keys() != {"ttl_30m_tokens", "ttl_12h_tokens"}:
        return None
    short = value["ttl_30m_tokens"]
    long = value["ttl_12h_tokens"]
    if (
        not isinstance(short, int)
        or not isinstance(long, int)
        or isinstance(short, bool)
        or isinstance(long, bool)
        or short < 0
        or long < 0
        or short + long != total
    ):
        return None
    return _CacheWritePartitions(short, twelve_hour=long)


def _catalog_cost(turn: TurnUsage, rates: Rates) -> float | None:
    """Cost at ``rates``; ``None`` when usage is incomplete, inconsistent, or a known
    12h cache write lacks its tariff."""
    prompt_total = turn.prompt.total
    output = turn.completion.total
    if prompt_total is None or output is None:
        return None
    cache_read = turn.prompt.cache_read or 0
    cache_write = turn.prompt.cache_write or 0
    uncached = turn.prompt.uncached
    if uncached is None:
        uncached = prompt_total - cache_read - cache_write
    if uncached < 0 or uncached + cache_read + cache_write != prompt_total:
        return None
    writes = _cache_write_partitions(turn, cache_write)
    if writes is None:
        return None
    if writes.twelve_hour and rates.cache_write_12h is None:
        # A known extended lifetime must never fall back to a cheaper tariff.
        return None
    cache_write_rate = rates.cache_write if rates.cache_write is not None else rates.input
    total = (
        uncached * rates.input
        + cache_read * rates.cached_input
        + writes.standard * cache_write_rate
        + writes.one_hour
        * (rates.cache_write_1h if rates.cache_write_1h is not None else cache_write_rate)
        + writes.twelve_hour * (rates.cache_write_12h or 0.0)
        + output * rates.output
    )
    return total / _TOKENS_PER_MILLION


# --------------------------------------------------------------------------- public pricing


@dataclass(frozen=True, slots=True)
class PricedAttempt:
    """One provider attempt's cost. ``cost_usd`` is ``None`` only when unpriced."""

    cost_usd: float | None
    status: AttemptCostStatus
    is_approx: bool = False
    """A list-price equivalent for subscription usage, not an amount billed."""
    pricing_version: str | None = None
    """Catalog version, ``"provider"`` for upstream-reported cost, else ``None``."""


@dataclass(frozen=True, slots=True)
class PricedRollup:
    """Cost across attempts. ``partial`` sums only the priced calls (a lower bound)."""

    cost_usd: float | None
    status: CostStatus
    is_approx: bool = False
    priced_calls: int = 0
    """Calls with a known cost, including free ones."""
    unpriced_calls: int = 0
    total_calls: int = 0


_FREE = PricedAttempt(cost_usd=0.0, status="free")
_UNPRICED = PricedAttempt(cost_usd=None, status="unpriced")


def price_turn_usage(attempt: TurnUsage, *, catalog: PricingCatalog | None = None) -> PricedAttempt:
    """Price one provider attempt without network access.

    Precedence: a positive upstream-reported cost, local providers (free), the
    catalog, then an upstream-reported zero (free). Anything else is unpriced.
    """
    if attempt.cost_usd is not None and attempt.cost_usd > 0:
        return PricedAttempt(
            attempt.cost_usd,
            "priced",
            is_approx=attempt.cost_is_approx,
            pricing_version=PROVIDER_PRICING_VERSION,
        )
    provider = provider_name(attempt)
    if provider in LOCAL_PROVIDERS:
        return _FREE
    if catalog is None:
        catalog = active_catalog()
    rates = catalog.resolve(attempt)
    cost = _catalog_cost(attempt, rates) if rates is not None else None
    if rates is None or cost is None:
        return _FREE if attempt.cost_usd is not None else _UNPRICED
    if rates.is_free:
        return PricedAttempt(0.0, "free", pricing_version=catalog.catalog_version)
    return PricedAttempt(
        cost,
        "priced",
        is_approx=attempt.cost_is_approx or provider in SUBSCRIPTION_PROVIDERS,
        pricing_version=catalog.catalog_version,
    )


def aggregate_priced(priced: Iterable[PricedAttempt | PricedRollup]) -> PricedRollup:
    """Roll up disjoint attempts or subtotals, preserving unknown and free calls."""
    total = 0.0
    priced_calls = unpriced_calls = paid_calls = 0
    is_approx = False
    for item in priced:
        if isinstance(item, PricedRollup):
            priced_calls += item.priced_calls
            unpriced_calls += item.unpriced_calls
            total += item.cost_usd or 0.0
            if item.status in ("priced", "partial"):
                paid_calls += 1
                is_approx |= item.is_approx
            continue
        if item.cost_usd is None:
            unpriced_calls += 1
            continue
        priced_calls += 1
        total += item.cost_usd
        if item.status == "priced":
            paid_calls += 1
            is_approx = is_approx or item.is_approx
    total_calls = priced_calls + unpriced_calls
    status: CostStatus
    cost_usd: float | None
    if unpriced_calls:
        # Free calls alongside unpriced ones say nothing about the real total.
        status, cost_usd = ("partial", total) if paid_calls else ("unpriced", None)
    elif not total_calls:
        status, cost_usd = "unpriced", None
    elif paid_calls:
        status, cost_usd = "priced", total
    else:
        status, cost_usd = "free", 0.0
    return PricedRollup(
        cost_usd=cost_usd,
        status=status,
        is_approx=is_approx,
        priced_calls=priced_calls,
        unpriced_calls=unpriced_calls,
        total_calls=total_calls,
    )


def aggregate_priced_attempts(
    attempts: Sequence[TurnUsage], *, catalog: PricingCatalog | None = None
) -> PricedRollup:
    """Price and roll up provider attempts. No attempts yields ``unpriced``/``None``."""
    if not attempts:
        return aggregate_priced(())
    if catalog is None:
        catalog = active_catalog()
    return aggregate_priced(price_turn_usage(attempt, catalog=catalog) for attempt in attempts)
