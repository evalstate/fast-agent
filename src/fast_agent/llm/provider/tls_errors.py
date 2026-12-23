"""Typed TLS errors shared by provider trust setup and request handling."""

import ssl

from fast_agent.core.exceptions import walk_exception_chain


class ProviderTLSError(RuntimeError):
    """A normalized TLS failure with no request or transport details."""

    category: str
    summary: str

    def __init__(self) -> None:
        super().__init__(self.summary)


class ProviderTLSConfigurationError(ProviderTLSError):
    """A provider cannot establish the configured CA trust before connecting."""

    category = "tls_configuration"
    summary = (
        "Provider TLS trust could not be configured. Check the CA store and "
        "provider_tls_trust setting."
    )


class ProviderTLSVerificationError(ProviderTLSError):
    """The transport rejected a certificate."""

    category = "tls_verification"
    summary = (
        "TLS certificate verification failed. Check the endpoint hostname, "
        "system clock and configured CA trust."
    )


PROVIDER_TLS_REMEDIATION = {
    ProviderTLSConfigurationError.category: "check_ca_trust_configuration",
    ProviderTLSVerificationError.category: "check_certificate_and_ca_trust",
}


def is_tls_verification_error(error: BaseException) -> bool:
    """Recognize typed certificate rejections, even inside transport timeouts."""
    return any(_is_certificate_rejection(cause) for cause in walk_exception_chain(error))


def normalize_provider_tls_error(
    error: BaseException, *, outer_context: BaseException | None = None
) -> ProviderTLSError | None:
    """Return a safe terminal error without keeping the original exception chain."""
    for cause in walk_exception_chain(error, outer_context=outer_context):
        if isinstance(cause, ProviderTLSConfigurationError):
            return ProviderTLSConfigurationError()
        if _is_certificate_rejection(cause):
            return ProviderTLSVerificationError()
    return None


def _is_certificate_rejection(error: BaseException) -> bool:
    # aiohttp's ClientConnectorCertificateError inherits ssl.CertificateError,
    # which is an alias of SSLCertVerificationError.
    return isinstance(error, (ssl.SSLCertVerificationError, ProviderTLSVerificationError))
