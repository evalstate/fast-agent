from typing import TYPE_CHECKING, cast

import pytest

from fast_agent.ui.prompt.status_bar.service_tier import (
    SERVICE_TIER_DISABLED_COLOR,
    SERVICE_TIER_FAST_COLOR,
    SERVICE_TIER_FLEX_COLOR,
    SERVICE_TIER_GLYPH,
    SERVICE_TIER_ULTRAFAST_COLOR,
    SERVICE_TIER_ULTRAFAST_FOREGROUND,
    cycle_service_tier,
    render_service_tier_indicator,
)

if TYPE_CHECKING:
    from fast_agent.commands.model_capabilities import ServiceTierValue


@pytest.mark.parametrize(
    ("supported", "service_tier", "expected"),
    [
        pytest.param(False, None, None, id="unsupported-hidden"),
        pytest.param(
            True,
            None,
            f"<style bg='{SERVICE_TIER_DISABLED_COLOR}'>{SERVICE_TIER_GLYPH}</style>",
            id="disabled-dim",
        ),
        pytest.param(
            True,
            "fast",
            f"<style bg='{SERVICE_TIER_FAST_COLOR}'>{SERVICE_TIER_GLYPH}</style>",
            id="fast-red",
        ),
        pytest.param(
            True,
            "flex",
            f"<style bg='{SERVICE_TIER_FLEX_COLOR}'>{SERVICE_TIER_GLYPH}</style>",
            id="flex-blue",
        ),
        pytest.param(
            True,
            "ultrafast",
            f"<style fg='{SERVICE_TIER_ULTRAFAST_FOREGROUND}' bg='{SERVICE_TIER_ULTRAFAST_COLOR}'>{SERVICE_TIER_GLYPH}</style>",
            id="ultrafast-yellow-bg-red-fg",
        ),
    ],
)
def test_render_service_tier_indicator(
    supported: bool,
    service_tier: "ServiceTierValue | None",
    expected: str | None,
) -> None:
    assert render_service_tier_indicator(supported=supported, service_tier=service_tier) == expected


@pytest.mark.parametrize(
    ("current", "allowed_tiers", "expected"),
    [
        pytest.param(None, None, "fast", id="default-none-to-fast"),
        pytest.param("fast", None, "ultrafast", id="default-fast-to-ultrafast"),
        pytest.param("ultrafast", None, "flex", id="default-ultrafast-to-flex"),
        pytest.param("flex", None, None, id="default-flex-to-none"),
        pytest.param("flex", ("fast",), "fast", id="unavailable-current-uses-first-allowed"),
        pytest.param(None, ("fast",), "fast", id="fast-only-none-to-fast"),
        pytest.param("fast", ("fast",), None, id="fast-only-fast-to-none"),
        pytest.param(None, ("flex",), "flex", id="flex-only-none-to-flex"),
        pytest.param("flex", ("flex",), None, id="flex-only-flex-to-none"),
        pytest.param(None, ("fast", "fast", "flex"), "fast", id="dedup-none-to-fast"),
        pytest.param("fast", ("fast", "fast", "flex"), "flex", id="dedup-fast-to-flex"),
        pytest.param(None, ("unsupported", "flex", "fast"), "flex", id="ignores-unsupported"),
        pytest.param(None, (), None, id="empty-allowed-from-none"),
        pytest.param("fast", (), None, id="empty-allowed-from-fast"),
    ],
)
def test_cycle_service_tier(
    current: "ServiceTierValue | None",
    allowed_tiers: tuple[str, ...] | None,
    expected: "ServiceTierValue | None",
) -> None:
    if allowed_tiers is None:
        assert cycle_service_tier(current) == expected
    else:
        assert (
            cycle_service_tier(
                current,
                allowed_tiers=cast("tuple[ServiceTierValue, ...]", allowed_tiers),
            )
            == expected
        )
