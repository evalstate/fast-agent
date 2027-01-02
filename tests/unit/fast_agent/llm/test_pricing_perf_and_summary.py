from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

from fast_agent.constants import (
    FAST_AGENT_TIMING,
    FAST_AGENT_TOOL_TIMING,
    FAST_AGENT_USAGE,
)
from fast_agent.llm import pricing
from fast_agent.llm.pricing import (
    aggregate_priced_attempts,
    parse_catalog,
    price_turn_usage,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.turn_perf import compute_turn_perf
from fast_agent.llm.turn_summary import ReceiptWatermark, build_turn_summary
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    InferenceTiming,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.session import SessionChildLinkSnapshot
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.subagent_runs import (
    HcChildLedgerSnapshot,
    collect_hc_child_ledger_snapshots,
    collect_hc_child_usage_rollups,
)
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.session_manager import Session

pytestmark = pytest.mark.unit

_T0 = datetime(2026, 6, 3, 12, 0, tzinfo=UTC).timestamp()  # a Wednesday


def _rule(rule_id: str, model: str, rates: dict[str, str], **match: object) -> dict[str, object]:
    return {"id": rule_id, "match": {"model": {"values": [model]}, **match}, "rates": rates}


_RATES = {"input": "2.00", "cache_read": "0.20", "output": "10.00"}
CATALOG = parse_catalog(
    {
        "schema": "fast-agent.pricing/v1",
        "catalog_version": "2026-01-01.1",
        "currency": "USD",
        "unit": "usd_per_million_tokens",
        "rules": [
            _rule("paid", "paid-model", _RATES, providers=["openai", "copilot", "codexresponses"]),
            _rule(
                "paid-batch",
                "paid-model",
                {"input": "1.00", "cache_read": "0.10", "output": "5.00"},
                providers=["openai"],
                service_tiers=["batch"],
            ),
            _rule(
                "gift",
                "gift-model",
                {"input": "0", "cache_read": "0", "output": "0"},
                providers=["openai"],
            ),
            _rule(
                "writer",
                "writer-model",
                {**_RATES, "cache_write": "2.50", "cache_write_1h": "4.00"},
                providers=["anthropic"],
            ),
            _rule(
                "ttl",
                "ttl-model",
                {**_RATES, "cache_write": "2.50", "cache_write_12h": "5.00"},
                providers=["openai"],
            ),
            {
                **_rule("weekend", "clock-model", _RATES, providers=["openai"]),
                "match": {
                    "model": {"values": ["clock-model"]},
                    "providers": ["openai"],
                    "utc_weekdays": ["sat", "sun"],
                },
            },
            {
                **_rule("long", "window-model", _RATES, providers=["openai"]),
                "prompt_tokens": {"minimum": 1001},
            },
            {
                **_rule("retired", "old-model", _RATES, providers=["openai"]),
                "effective": {"until": "2026-01-01T00:00:00Z"},
            },
            _rule(
                "routed",
                "routed-model",
                _RATES,
                providers=["hf"],
                upstream_providers=["together"],
            ),
        ],
    }
)


def _attempt(
    model: str = "paid-model",
    *,
    provider: Provider = Provider.OPENAI,
    prompt: int = 1_000_000,
    completion: int = 100_000,
    cache_read: int | None = None,
    cache_write: int | None = None,
    reasoning: int | None = None,
    **fields: object,
) -> TurnUsage:
    schema = UsageSchema.ANTHROPIC if provider is Provider.ANTHROPIC else UsageSchema.OPENAI_CHAT
    if schema is UsageSchema.ANTHROPIC:
        uncached = prompt - (cache_read or 0) - (cache_write or 0)
        prompt_usage = PromptTokenUsage(
            total=prompt,
            uncached=uncached,
            cache_read=cache_read or 0,
            cache_write=cache_write or 0,
        )
    else:
        prompt_usage = PromptTokenUsage(
            total=prompt, cache_read=cache_read, cache_write=cache_write
        )
    values: dict[str, object] = {
        "provider": provider,
        "usage_schema": schema,
        "model": model,
        "prompt": prompt_usage,
        "completion": CompletionTokenUsage(total=completion, reasoning=reasoning),
        "timestamp": _T0,
        **fields,
    }
    return TurnUsage.model_validate(values)


def _price(attempt: TurnUsage) -> pricing.PricedAttempt:
    return price_turn_usage(attempt, catalog=CATALOG)


# --------------------------------------------------------------------------- pricing


def test_catalog_price_charges_each_token_bucket() -> None:
    priced = _price(_attempt(cache_read=400_000))

    # 600k uncached @ $2 + 400k cached @ $0.20 + 100k output @ $10
    assert priced.cost_usd == pytest.approx(1.2 + 0.08 + 1.0)
    assert (priced.status, priced.is_approx) == ("priced", False)
    assert priced.pricing_version == "2026-01-01.1"


@pytest.mark.parametrize("provider", [Provider.COPILOT, Provider.CODEX_RESPONSES])
def test_subscription_providers_get_an_approximate_list_price(provider: Provider) -> None:
    priced = _price(_attempt(provider=provider))

    assert priced.cost_usd == pytest.approx(3.0)
    assert (priced.status, priced.is_approx) == ("priced", True)


def test_subscription_model_prefix_falls_back_to_the_underlying_model() -> None:
    priced = _price(_attempt("copilot.paid-model", provider=Provider.COPILOT))

    assert priced.cost_usd == pytest.approx(3.0)
    assert priced.is_approx is True


def test_positive_upstream_cost_wins_and_is_exact() -> None:
    priced = _price(_attempt(provider=Provider.COPILOT, cost_usd=0.42))

    assert (priced.cost_usd, priced.status, priced.is_approx) == (0.42, "priced", False)


def test_unmatched_model_is_unpriced_never_zero() -> None:
    priced = _price(_attempt("mystery-model"))

    assert (priced.cost_usd, priced.status) == (None, "unpriced")


def test_zero_rate_rule_and_upstream_zero_are_free() -> None:
    assert _price(_attempt("gift-model")).status == "free"
    assert _price(_attempt("gift-model")).cost_usd == 0.0
    upstream_zero = _price(_attempt("mystery-model", cost_usd=0.0))
    assert (upstream_zero.cost_usd, upstream_zero.status) == (0.0, "free")


def test_local_provider_is_free(monkeypatch: pytest.MonkeyPatch) -> None:
    attempt = _attempt("llama-local", provider=Provider.GENERIC)
    monkeypatch.setattr(pricing, "provider_name", lambda _turn: "ollama")

    assert _price(attempt).status == "free"


@pytest.mark.parametrize(
    ("fields", "model", "expected"),
    [
        ({"service_tier": "batch"}, "paid-model", 1.5),
        ({"timestamp": None}, "paid-model", 3.0),
        ({"timestamp": None}, "clock-model", None),
        ({"timestamp": None}, "old-model", None),
        ({}, "clock-model", None),  # Wednesday; rule is weekend-only
        ({"timestamp": _T0 + 3 * 86_400}, "clock-model", 3.0),  # Saturday
        ({}, "old-model", None),  # after effective.until
        ({"timestamp": datetime(2025, 6, 1, tzinfo=UTC).timestamp()}, "old-model", 3.0),
    ],
)
def test_rule_matching_honours_tier_weekday_and_effective_window(
    fields: dict[str, Any], model: str, expected: float | None
) -> None:
    assert _price(_attempt(model, **fields)).cost_usd == (
        None if expected is None else pytest.approx(expected)
    )


def test_rule_matching_honours_prompt_bounds_and_upstream_provider() -> None:
    assert _price(_attempt("window-model", prompt=1000, completion=0)).cost_usd is None
    assert _price(_attempt("window-model", prompt=1001, completion=0)).cost_usd is not None
    assert (
        _price(
            _attempt("routed-model", provider=Provider.HUGGINGFACE, prompt=1000, completion=0)
        ).cost_usd
        is None
    )
    assert (
        _price(
            _attempt(
                "routed-model",
                provider=Provider.HUGGINGFACE,
                prompt=1000,
                completion=0,
                upstream_provider="Together",
            )
        ).cost_usd
        is not None
    )


def test_anthropic_one_hour_cache_writes_use_their_own_rate() -> None:
    attempt = _attempt(
        "writer-model",
        provider=Provider.ANTHROPIC,
        prompt=1_000_000,
        completion=0,
        cache_write=1_000_000,
        raw_usage={
            "cache_creation": {
                "ephemeral_5m_input_tokens": 400_000,
                "ephemeral_1h_input_tokens": 600_000,
            }
        },
    )

    assert _price(attempt).cost_usd == pytest.approx(0.4 * 2.5 + 0.6 * 4.0)


def test_openai_twelve_hour_cache_writes_use_their_own_rate() -> None:
    def priced(model: str) -> pricing.PricedAttempt:
        return _price(
            _attempt(
                model,
                prompt=1_000_000,
                completion=0,
                cache_write=1_000_000,
                raw_usage={
                    "input_tokens_details": {
                        "cache_write_tokens_details": {
                            "ttl_30m_tokens": 250_000,
                            "ttl_12h_tokens": 750_000,
                        }
                    }
                },
            )
        )

    assert priced("ttl-model").cost_usd == pytest.approx(0.25 * 2.5 + 0.75 * 5.0)
    # A known 12h write must not fall back to a cheaper tariff.
    assert priced("paid-model").status == "unpriced"


@pytest.mark.parametrize(
    ("provider", "tier", "factor"),
    [
        (Provider.RESPONSES, "standard", 1),
        (Provider.RESPONSES, "batch", 0.5),
        (Provider.RESPONSES, "fast", 2),
        (Provider.COPILOT, "standard", 1),
    ],
)
@pytest.mark.parametrize(("prompt", "standard_cost"), [(272_000, 2.2688), (272_001, 4.517616)])
def test_bundled_astra_63_prices_entire_request_at_context_tier(
    provider: Provider, tier: str, factor: float, prompt: int, standard_cost: float
) -> None:
    # OpenAI's GPT-6.3 Astra model page: 2k reads, 4k short + 5k long writes,
    # 1k output, ordinary input for the rest. Crossing 272k reprices all buckets.
    attempt = _attempt(
        "gpt-6.3-astra",
        provider=provider,
        service_tier=tier,
        prompt=prompt,
        completion=1_000,
        cache_read=2_000,
        cache_write=9_000,
        raw_usage={
            "input_tokens_details": {
                "cache_write_tokens_details": {"ttl_30m_tokens": 4_000, "ttl_12h_tokens": 5_000}
            }
        },
    )
    catalog = pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    assert catalog is not None
    assert price_turn_usage(attempt, catalog=catalog).cost_usd == pytest.approx(
        standard_cost * factor
    )


@pytest.mark.parametrize("tier", ["ultrafast", "flex"])
def test_bundled_astra_63_has_no_price_for_unsupported_tier(tier: str) -> None:
    catalog = pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    assert catalog is not None
    attempt = _attempt("gpt-6.3-astra", service_tier=tier)
    assert price_turn_usage(attempt, catalog=catalog).status == "unpriced"


@pytest.mark.parametrize(
    ("model", "standard_cost"),
    [("claude-opus-5-6", 4.99), ("claude-sonnet-5-6", 2.495)],
)
@pytest.mark.parametrize(("tier", "factor"), [("standard", 1.0), ("batch", 0.5)])
def test_bundled_claude_56_batch_discount_stacks_with_cache_pricing(
    model: str, standard_cost: float, tier: str, factor: float
) -> None:
    catalog = pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    assert catalog is not None
    # 600k base input + 200k cache hits + 50k 5-minute writes + 100k 1-hour writes
    # + 75k output. Anthropic's Batch API discounts every bucket by 50%.
    attempt = _attempt(
        model,
        provider=Provider.ANTHROPIC,
        service_tier=tier,
        prompt=950_000,
        completion=75_000,
        cache_read=200_000,
        cache_write=150_000,
        raw_usage={
            "cache_creation": {
                "ephemeral_5m_input_tokens": 50_000,
                "ephemeral_1h_input_tokens": 100_000,
            }
        },
    )

    priced = price_turn_usage(attempt, catalog=catalog)
    assert priced.status == "priced"
    assert priced.cost_usd == pytest.approx(standard_cost * factor)


def test_rollup_statuses() -> None:
    def rollup(*attempts: TurnUsage) -> pricing.PricedRollup:
        return aggregate_priced_attempts(attempts, catalog=CATALOG)

    paid, unknown, gift = _attempt(), _attempt("mystery-model"), _attempt("gift-model")
    approx = _attempt(provider=Provider.COPILOT)

    assert rollup() == pricing.PricedRollup(cost_usd=None, status="unpriced")
    assert rollup(paid, gift) == pricing.PricedRollup(3.0, "priced", False, 2, 0, 2)
    assert rollup(gift, gift) == pricing.PricedRollup(0.0, "free", False, 2, 0, 2)
    assert rollup(unknown) == pricing.PricedRollup(None, "unpriced", False, 0, 1, 1)
    # Priced + unpriced is a lower bound, never a fabricated total.
    assert rollup(paid, approx, unknown) == pricing.PricedRollup(6.0, "partial", True, 2, 1, 3)
    assert rollup(gift, unknown).cost_usd is None
    # A restored worker subtotal is equivalent to its original provider calls.
    assert pricing.aggregate_priced([rollup(paid), rollup(approx, unknown), rollup(gift)]) == (
        rollup(paid, approx, unknown, gift)
    )
    assert pricing.aggregate_priced([rollup(gift), rollup(unknown)]) == rollup(gift, unknown)


def test_hy41_flash_prices_only_deepinfra_on_hf() -> None:
    catalog = pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    attempt = _attempt(
        "tencent/Hy4.1-flash",
        provider=Provider.HUGGINGFACE,
        upstream_provider="deepinfra",
        cache_read=400_000,
    )
    # 600k uncached, 400k cached, 100k output.
    assert price_turn_usage(attempt, catalog=catalog).cost_usd == pytest.approx(0.05704)
    unrouted = attempt.model_copy(update={"upstream_provider": None})
    assert price_turn_usage(unrouted, catalog=catalog).cost_usd is None


def test_glm54_pricing_uses_the_reported_hf_backend() -> None:
    catalog = pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    attempt = _attempt(
        "zai-org/GLM-5.4", provider=Provider.HUGGINGFACE, cache_read=400_000, prompt=800_000
    )
    assert price_turn_usage(attempt, catalog=catalog).cost_usd is None
    # 400k uncached, 400k cached and 100k output.
    prime = attempt.model_copy(update={"upstream_provider": "primeintellect"})
    modal = attempt.model_copy(update={"upstream_provider": "modal"})
    assert price_turn_usage(prime, catalog=catalog).cost_usd == pytest.approx(0.968)
    assert price_turn_usage(modal, catalog=catalog).cost_usd == pytest.approx(1.104)


def test_deepseek_flash_1214_pricing_is_route_specific() -> None:
    catalog = pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    attempt = _attempt(
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        provider=Provider.HUGGINGFACE,
        upstream_provider="fireworks-ai",
        cache_read=400_000,
    )
    # 600k uncached, 400k cached, 100k output.
    assert price_turn_usage(attempt, catalog=catalog).cost_usd == pytest.approx(0.0756)
    coreweave = attempt.model_copy(update={"upstream_provider": "coreweave"})
    assert price_turn_usage(coreweave, catalog=catalog).cost_usd == pytest.approx(0.1512)
    unrouted = attempt.model_copy(update={"upstream_provider": None})
    assert price_turn_usage(unrouted, catalog=catalog).cost_usd is None


def test_hf_default_pricing_distinguishes_fireworks_from_legacy_together() -> None:
    catalog = pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    attempt = _attempt(
        "moonshotai/Kimi-K3.1-Pro",
        provider=Provider.HUGGINGFACE,
        upstream_provider="fireworks-ai",
        cache_read=400_000,
    )
    # Fireworks: 600k uncached @ $1 + 400k cached @ $0.10 + 100k output @ $5.
    assert price_turn_usage(attempt, catalog=catalog).cost_usd == pytest.approx(1.14)
    legacy = attempt.model_copy(update={"upstream_provider": "together"})
    assert price_turn_usage(legacy, catalog=catalog).cost_usd == pytest.approx(2.28)
    unknown = attempt.model_copy(update={"upstream_provider": None})
    assert price_turn_usage(unknown, catalog=catalog).cost_usd is None


def test_bundled_catalog_prices_a_shipped_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    catalog = pricing.active_catalog()
    priced = price_turn_usage(_attempt("claude-opus-5", provider=Provider.COPILOT))

    assert catalog is pricing.load_catalog(pricing.BUNDLED_CATALOG_PATH)
    assert priced.status == "priced"
    assert priced.is_approx is True


def _write_catalog(path: Path, version: str, input_rate: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": "fast-agent.pricing/v1",
                "catalog_version": version,
                "currency": "USD",
                "unit": "usd_per_million_tokens",
                "rules": [
                    _rule(
                        "only",
                        "override-model",
                        {"input": input_rate, "cache_read": "0", "output": "0"},
                    )
                ],
            }
        ),
        encoding="utf-8",
    )


def test_catalog_overrides_are_layered_and_reloaded_on_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    user_path, updater_path = pricing.catalog_override_paths()
    attempt = _attempt("override-model", completion=0)

    assert price_turn_usage(attempt).status == "unpriced"

    # The updater's download only applies when newer than the bundled catalog.
    _write_catalog(updater_path, "2000-01-01.1", "1.00")
    assert price_turn_usage(attempt).status == "unpriced"
    _write_catalog(updater_path, "2999-01-01.1", "1.00")
    assert price_turn_usage(attempt).cost_usd == pytest.approx(1.0)

    # The user's own override always wins, and edits are picked up by mtime/size.
    _write_catalog(user_path, "1.0", "7.00")
    assert price_turn_usage(attempt).cost_usd == pytest.approx(7.0)
    _write_catalog(user_path, "1.0", "11.00")
    os.utime(user_path, ns=(1, 1))
    assert price_turn_usage(attempt).cost_usd == pytest.approx(11.0)

    # A corrupt override falls through rather than breaking pricing.
    user_path.write_text("{not json", encoding="utf-8")
    assert price_turn_usage(attempt).cost_usd == pytest.approx(1.0)


# --------------------------------------------------------------------------- perf


def _channel(payload: object) -> list[TextContent]:
    return [TextContent(type="text", text=json.dumps(payload))]


def _assistant(
    *,
    end: float,
    duration_ms: float,
    ttft_ms: float | None,
    tokens: int,
    tool_calls: dict[str, tuple[str, dict[str, object]]] | None = None,
) -> PromptMessageExtended:
    timing: dict[str, object] = {"duration_ms": duration_ms, "end_time": end}
    if ttft_ms is not None:
        timing["ttft_ms"] = ttft_ms
    return PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="ok")],
        tool_calls={
            call_id: CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name=name, arguments=arguments),
            )
            for call_id, (name, arguments) in (tool_calls or {}).items()
        }
        or None,
        channels={
            FAST_AGENT_TIMING: _channel(timing),
            FAST_AGENT_USAGE: _channel(
                {
                    "schema": "fast-agent.usage/v2",
                    "provider_attempts": [{"model": "m", "completion": {"total": tokens}}],
                }
            ),
        },
    )


def _tool_results(timings_ms: dict[str, float]) -> PromptMessageExtended:
    return PromptMessageExtended(
        role="user",
        content=[],
        tool_results={
            call_id: CallToolResult(content=[TextContent(type="text", text="done")])
            for call_id in timings_ms
        },
        channels={
            FAST_AGENT_TOOL_TIMING: _channel(
                {call_id: {"timing_ms": ms} for call_id, ms in timings_ms.items()}
            )
        },
    )


def test_turn_perf_partitions_wall_time_into_phases() -> None:
    messages = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="go")]),
        # call 1: 100..102 (1s wait, 1s stream), then a 3s tool and a 4s process wait in parallel
        _assistant(
            end=102.0,
            duration_ms=2000,
            ttft_ms=1000,
            tokens=100,
            tool_calls={
                "t1": ("read_text_file", {"path": "x"}),
                "p1": ("process", {"action": "wait", "process_id": "p"}),
            },
        ),
        _tool_results({"t1": 3000, "p1": 4000}),
        # 1s uncovered gap, then call 2: 107..109.1 arrives as a burst (100ms of stream)
        _assistant(end=109.1, duration_ms=2100, ttft_ms=2000, tokens=50),
    ]

    perf = compute_turn_perf(messages)

    assert perf.call_count == 2
    assert perf.wait_s == pytest.approx(1.0 + 2.1)
    assert perf.stream_s == pytest.approx(1.0)
    assert perf.tools_s == pytest.approx(3.0)
    assert perf.process_s == pytest.approx(1.0)  # only the part not overlapped by the tool
    assert perf.other_s == pytest.approx(1.0)
    assert perf.wall_s == pytest.approx(9.1)
    assert (perf.ttft_s, perf.ttft_min_s, perf.ttft_max_s) == (1.0, 1.0, 2.0)
    # The burst call is excluded from tok/s: 100 tokens over 1s of streaming.
    assert perf.tok_per_s == pytest.approx(100.0)
    assert perf.tok_per_s_coverage == (1, 2)


def test_turn_perf_burst_threshold_is_configurable() -> None:
    messages = [_assistant(end=10.0, duration_ms=1100, ttft_ms=1000, tokens=30)]

    assert compute_turn_perf(messages).tok_per_s is None
    assert compute_turn_perf(messages, burst_ms=50).tok_per_s == pytest.approx(300.0)


def test_turn_perf_falls_back_to_usage_timing_without_messages() -> None:
    attempts = [
        _attempt(
            completion=200,
            timestamp=50.0,
            timing=InferenceTiming(duration_ms=3000, ttft_ms=1000),
        ),
        _attempt(completion=10, timestamp=60.0),  # failed retry: untimed
        _attempt(timestamp=None, timing=InferenceTiming(duration_ms=2000)),  # undated history
    ]

    perf = compute_turn_perf(turn_usage=attempts)

    assert perf.call_count == 1
    assert (perf.wait_s, perf.stream_s, perf.wall_s) == (1.0, 2.0, 3.0)
    assert perf.tok_per_s == pytest.approx(100.0)
    assert perf.tok_per_s_coverage == (1, 1)


def test_turn_perf_without_timed_calls_is_empty() -> None:
    perf = compute_turn_perf(turn_usage=[_attempt()])

    assert (perf.call_count, perf.wall_s, perf.ttft_s, perf.tok_per_s) == (0, 0.0, None, None)


# --------------------------------------------------------------------------- summary


def _child(
    child_id: str, attempts: list[TurnUsage], *, running: bool = False, name: str | None = None
) -> HcChildLedgerSnapshot:
    return HcChildLedgerSnapshot(
        child_session_id=child_id,
        display_name=name or child_id,
        running=running,
        attempts=tuple(attempts),
    )


@pytest.fixture
def bundled_pricing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Pin pricing to the bundled catalog, ignoring this machine's overrides."""
    monkeypatch.setenv("HOME", str(tmp_path / "no-overrides"))


@pytest.mark.usefixtures("bundled_pricing")
def test_watermark_attributes_each_hc_attempt_to_exactly_one_turn() -> None:
    watermark = ReceiptWatermark()
    first, second, third = (_attempt(prompt=100 * n, completion=n) for n in (1, 2, 3))

    turn_one = build_turn_summary(hc_children=[_child("c", [first])], watermark=watermark)
    preview = build_turn_summary(
        hc_children=[_child("c", [first, second, third])],
        watermark=watermark,
        advance_watermark=False,
    )
    turn_two = build_turn_summary(
        hc_children=[_child("c", [first, second, third])], watermark=watermark
    )
    turn_three = build_turn_summary(
        hc_children=[_child("c", [first, second, third])], watermark=watermark
    )

    # Main-model input_tokens stay 0 when only hc children ran; child deltas appear in delegated/turn_cost.
    assert [s.input_tokens for s in (turn_one, preview, turn_two, turn_three)] == [0, 0, 0, 0]
    assert [
        sum(d.input_tokens for d in s.delegated) for s in (turn_one, preview, turn_two, turn_three)
    ] == [100, 500, 500, 0]
    assert turn_three.total_input_tokens == 600
    assert turn_three.delegated == ()
    assert watermark.to_dict() == {"c": 3}
    assert ReceiptWatermark.from_dict(watermark.to_dict()) == watermark


def test_watermark_clamps_when_a_child_history_shrinks() -> None:
    watermark = ReceiptWatermark.from_dict({"c": 5, "junk": "x", "negative": -1})
    assert watermark.to_dict() == {"c": 5}

    compacted = [_attempt(), _attempt()]
    assert watermark.delta("c", compacted) == ()
    assert watermark.to_dict() == {"c": 2}
    assert watermark.delta("c", [*compacted, _attempt(prompt=7)])[0].prompt.total == 7


@pytest.mark.usefixtures("bundled_pricing")
def test_turn_summary_conserves_tokens_and_orders_delegated_rows() -> None:
    main_old = _attempt("claude-opus-5", provider=Provider.ANTHROPIC, prompt=1000, completion=100)
    main_new = _attempt(
        "claude-opus-5",
        provider=Provider.ANTHROPIC,
        prompt=2000,
        completion=200,
        cache_read=1500,
        cache_write=100,
        reasoning=50,
        tool_calls=2,
        timing=InferenceTiming(duration_ms=4000, ttft_ms=1000),
    )
    sub_old = _attempt("claude-opus-5", provider=Provider.ANTHROPIC, prompt=10, completion=1)
    sub_new = _attempt("claude-opus-5", provider=Provider.ANTHROPIC, prompt=300, completion=30)
    cheap = _attempt("claude-opus-5", provider=Provider.ANTHROPIC, prompt=400, completion=40)
    costly = _attempt("claude-opus-5", provider=Provider.ANTHROPIC, prompt=40_000, completion=400)
    seen = _attempt("claude-opus-5", provider=Provider.ANTHROPIC, prompt=5, completion=5)
    watermark = ReceiptWatermark({"quiet": 1})

    summary = build_turn_summary(
        main_turn_attempts=[main_new],
        subagent_turn_attempts=[sub_new],
        all_main_attempts=[main_old, main_new],
        all_subagent_attempts=[sub_old, sub_new],
        hc_children=[
            _child("cheap", [cheap]),
            _child("costly", [costly]),
            _child("idle-runner", [], running=True),
            _child("quiet", [seen]),  # nothing new, not running: no row
        ],
        watermark=watermark,
        subagent_ledgers_count=2,
        context_tokens=50_000,
        context_window=200_000,
        compaction_trigger_tokens=170_000,
    )

    assert summary.input_tokens == 2000
    assert summary.cached_input_tokens == 1500
    assert summary.cache_write_tokens == 100
    assert summary.uncached_input_tokens == 400
    assert summary.cache_hit_pct == pytest.approx(1500 / 2000 * 100)
    assert summary.output_tokens == 200
    assert summary.reasoning_tokens == 50
    assert summary.tool_calls == 2
    assert summary.total_input_tokens == 2000 + 300 + 400 + 40_000 + 1000 + 10 + 5
    assert summary.total_cached_tokens == 1500
    assert summary.total_output_tokens == 200 + 30 + 40 + 400 + 100 + 1 + 5
    assert summary.main_cost.cost_usd is not None
    assert summary.cost_accruing is True
    assert summary.turn_cost.status == "priced"
    assert summary.turn_cost.total_calls == 4
    assert summary.session_cost.total_calls == 7
    assert summary.session_cost.cost_usd is not None
    assert summary.turn_cost.cost_usd is not None
    assert summary.session_cost.cost_usd > summary.turn_cost.cost_usd

    assert [(row.kind, row.name, row.running, row.count) for row in summary.delegated] == [
        ("hc", "idle-runner", True, 1),
        ("hc", "costly", False, 1),
        ("hc", "cheap", False, 1),
        ("subagent", "2 subagents", False, 2),
    ]
    assert summary.delegated[1].input_tokens == 40_000
    assert summary.delegated[0].cost_usd is None
    assert sum(row.cost_usd or 0.0 for row in summary.delegated) < summary.turn_cost.cost_usd
    assert watermark.to_dict() == {"quiet": 1, "cheap": 1, "costly": 1, "idle-runner": 0}

    receipt = summary.to_turn_receipt_item(item_id="receipt-1", turn_id="turn-1")
    assert (receipt.item_id, receipt.turn_id) == ("receipt-1", "turn-1")
    assert receipt.input_tokens == summary.input_tokens
    assert receipt.uncached_input_tokens == summary.uncached_input_tokens
    assert receipt.hop_count == 1
    assert receipt.wall_time_s == pytest.approx(4.0)
    assert (receipt.wait_s, receipt.stream_s, receipt.tools_s) == (1.0, 3.0, 0.0)
    assert receipt.ttft_s == 1.0
    assert receipt.output_tok_per_s == pytest.approx(200 / 3)
    assert receipt.tok_per_s_coverage == (1, 1)
    assert receipt.reasoning_pct == pytest.approx(50 / 200 * 100)
    assert receipt.context_used_pct == pytest.approx(25.0)
    assert (receipt.context_tokens_used, receipt.context_window_max) == (50_000, 200_000)
    assert receipt.compaction_trigger_tokens == 170_000
    assert receipt.main_cost_usd == summary.main_cost.cost_usd
    assert receipt.cost_usd == summary.turn_cost.cost_usd
    assert receipt.session_cost_usd == summary.session_cost.cost_usd
    assert (receipt.cost_status, receipt.session_cost_status) == ("priced", "priced")
    assert receipt.cost_accruing is True
    assert receipt.unpriced_calls == 0
    assert receipt.delegated == summary.delegated


@pytest.mark.usefixtures("bundled_pricing")
def test_turn_summary_reports_partial_and_approximate_costs() -> None:
    summary = build_turn_summary(
        main_turn_attempts=[_attempt("claude-opus-5", provider=Provider.COPILOT)],
        subagent_turn_attempts=[_attempt("mystery-model", provider=Provider.GENERIC)],
    )
    receipt = summary.to_turn_receipt_item(item_id="r", turn_id="t")

    assert (receipt.cost_status, receipt.cost_is_approx, receipt.unpriced_calls) == (
        "partial",
        True,
        1,
    )
    assert receipt.cost_usd is not None and receipt.cost_usd > 0
    [subagents] = receipt.delegated
    assert (subagents.name, subagents.cost_status, subagents.cost_usd) == (
        "1 subagent",
        "unpriced",
        None,
    )
    # No timed calls: phase durations are unknown rather than zero.
    assert (receipt.wait_s, receipt.ttft_s, receipt.output_tok_per_s) == (None, None, None)


# --------------------------------------------------------------------------- hc child ledgers


def _write_child_history(child: Session, attempts: list[dict[str, object]]) -> Path:
    history = child.directory / "history_worker.json"
    history.write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "channels": {
                            FAST_AGENT_USAGE: [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {
                                            "schema": "fast-agent.usage/v2",
                                            "provider_attempts": [attempt],
                                        }
                                    ),
                                }
                            ]
                        },
                    }
                    for attempt in attempts
                ]
            }
        ),
        encoding="utf-8",
    )
    return history


def _usage_attempt(prompt: int) -> dict[str, object]:
    return {
        "provider": "copilot",
        "usage_schema": "openai-responses",
        "model": "claude-opus-5",
        "prompt": {"total": prompt},
        "completion": {"total": 10},
    }


@pytest.mark.usefixtures("bundled_pricing")
def test_hc_child_ledgers_are_named_cached_and_priced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fast_agent.session import subagent_runs
    from fast_agent.session.snapshot import (
        SessionAgentSnapshot,
        SessionUsageSummarySnapshot,
    )

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=8,
    )
    parent = manager.create_session()
    child = manager.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="lead",
            tool_name="hc",
            hc_terminal_id="t9",
            hc_name="reviewer",
        ),
    )
    history = _write_child_history(child, [_usage_attempt(1000)])
    snapshot = child.load_snapshot_unlocked()
    snapshot.continuation.agents["worker"] = SessionAgentSnapshot(history_file=history.name)
    snapshot.analysis.usage_summary = SessionUsageSummarySnapshot(
        prompt_tokens=1000, completion_tokens=10, provider_attempts=1, model="claude-opus-5"
    )
    (child.directory / "session.json").write_text(
        json.dumps(snapshot.model_dump(mode="json")), encoding="utf-8"
    )

    parses: list[Path] = []
    parse = subagent_runs._parse_history_usage_attempts
    monkeypatch.setattr(
        subagent_runs,
        "_parse_history_usage_attempts",
        lambda path: parses.append(path) or parse(path),
    )

    [ledger] = collect_hc_child_ledger_snapshots(manager, parent=parent)
    [again] = collect_hc_child_ledger_snapshots(manager, parent=parent, parent_agent_name="lead")
    assert collect_hc_child_ledger_snapshots(manager, parent=parent, parent_agent_name="x") == ()

    assert ledger.harness == "fast-agent"
    assert (ledger.child_session_id, ledger.display_name) == (child.session_id, "reviewer")
    assert [attempt.prompt.total for attempt in ledger.attempts] == [1000]
    assert again.attempts == ledger.attempts
    assert len(parses) == 1  # unchanged file is not re-parsed

    # The persisted summary has no provider cost; the rollup prices it from the catalog.
    [rollup] = collect_hc_child_usage_rollups(manager, parent=parent)
    assert rollup.cost_usd is not None and rollup.cost_usd > 0
    assert len(parses) == 1

    _write_child_history(child, [_usage_attempt(1000), _usage_attempt(2000)])
    [grown] = collect_hc_child_ledger_snapshots(manager, parent=parent)
    assert [attempt.prompt.total for attempt in grown.attempts] == [1000, 2000]
    assert len(parses) == 2
