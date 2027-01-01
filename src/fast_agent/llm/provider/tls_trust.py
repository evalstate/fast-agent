"""Translate shared CA selection failures into terminal provider errors."""

from typing import Literal

from fast_agent.llm.provider.tls_errors import ProviderTLSConfigurationError
from fast_agent.net.tls_trust import TLSConfigurationError, TLSTrust, resolve_tls


def resolve_provider_tls(
    policy: Literal["auto", "system", "certifi"], *, trust_env: bool = True
) -> TLSTrust:
    try:
        return resolve_tls(policy, trust_env=trust_env)
    except TLSConfigurationError:
        raise ProviderTLSConfigurationError() from None
