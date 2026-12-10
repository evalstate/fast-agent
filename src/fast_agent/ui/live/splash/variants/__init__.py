"""Splash variant registry. Each module exposes a module-level ``VARIANT``."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fast_agent.ui.live.splash.core import SplashVariant

# Order here is the playground's 1..n key order.
VARIANT_MODULES: tuple[str, ...] = ("logo", "wordmark", "splash", "atomic", "minimal", "reference")


def load_variants() -> list[SplashVariant]:
    """Import every available variant; missing modules are skipped (work in progress)."""
    found: list[SplashVariant] = []
    for mod_name in VARIANT_MODULES:
        try:
            module = importlib.import_module(f"{__name__}.{mod_name}")
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.endswith(f".{mod_name}"):
                continue
            raise
        found.append(module.VARIANT)
    return found


def get_variant(name: str) -> SplashVariant:
    for variant in load_variants():
        if variant.name == name:
            return variant
    raise KeyError(name)
