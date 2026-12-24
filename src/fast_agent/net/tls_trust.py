"""Client-scoped CA trust for outbound HTTPS and WSS connections."""

from __future__ import annotations

import os
import platform
import re
import ssl
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import certifi
import httpx2

# The distro bundle search order used by HTTPX2's Linux system trust policy.
_DISTRO_BUNDLES = tuple(
    Path(path)
    for path in (
        "/etc/ssl/cert.pem",
        "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        "/etc/pki/tls/cert.pem",
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/ssl/ca-bundle.pem",
    )
)
_HASHED_ENTRY = re.compile(r"[0-9a-fA-F]{8}\.\d+")
_FIRST_HASHED_CA = re.compile(r"[0-9a-f]{8}\.0")


class TLSConfigurationError(ValueError):
    """No usable trust store for the requested policy."""


@dataclass(frozen=True)
class TLSTrust:
    context: ssl.SSLContext
    source: Literal["system", "certifi", "env"]
    fallback: bool = False


@dataclass(frozen=True)
class _SystemPaths:
    cafile: Path
    capath: Path
    distro_bundles: tuple[Path, ...]
    additional_capaths: tuple[Path, ...]


def _system_paths() -> _SystemPaths:
    defaults = ssl.get_default_verify_paths()
    return _SystemPaths(
        Path(defaults.openssl_cafile),
        Path(defaults.openssl_capath),
        _DISTRO_BUNDLES,
        (Path("/etc/ssl/certs"), Path("/etc/pki/tls/certs")),
    )


def _path_mode(path: Path) -> int | None:
    """Return None only for an absent path, not a dangling symlink."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        # A broken symlink in an ancestor also produces ENOENT.
        for parent in path.parents:
            try:
                parent_mode = parent.lstat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(parent_mode):
                parent.stat()
            break
        return None
    return path.stat().st_mode if stat.S_ISLNK(mode) else mode


def _is_file(path: Path) -> bool:
    mode = _path_mode(path)
    if mode is not None and not stat.S_ISREG(mode):
        raise TLSConfigurationError()
    return mode is not None


def _is_directory(path: Path) -> bool:
    mode = _path_mode(path)
    if mode is not None and not stat.S_ISDIR(mode):
        raise TLSConfigurationError()
    return mode is not None


def _new_context() -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.verify_flags |= ssl.VERIFY_X509_STRICT | ssl.VERIFY_X509_PARTIAL_CHAIN
    return context


def _file_context(cafile: Path, *, capath: Path | None = None) -> ssl.SSLContext:
    context = _new_context()
    context.load_verify_locations(cafile=cafile, capath=capath)
    if not context.cert_store_stats()["x509"]:
        raise TLSConfigurationError()
    return context


def _directory_context(capath: str | Path) -> ssl.SSLContext:
    context = _new_context()
    context.load_verify_locations(capath=capath)
    return context


def _hashed_store(path: Path) -> Literal["usable", "invalid", "unhashed"]:
    # A certificate lookup starts at the lowercase subject hash's .0 entry.
    # An invalid hashed layout still indicates a configured store: do not
    # bypass it in favor of a distro bundle.
    has_hashes = False
    with os.scandir(path) as entries:
        for entry in entries:
            if not _HASHED_ENTRY.fullmatch(entry.name):
                continue
            has_hashes = True
            if not _FIRST_HASHED_CA.fullmatch(entry.name):
                continue
            try:
                candidate = Path(entry.path)
                if _is_file(candidate):
                    _file_context(candidate)
                    return "usable"
            except (OSError, TLSConfigurationError):
                continue
    return "invalid" if has_hashes else "unhashed"


def _env_context() -> ssl.SSLContext | None:
    cafile = os.environ.get("SSL_CERT_FILE")
    if cafile is not None:
        if not cafile.strip() or not _is_file(Path(cafile)):
            raise TLSConfigurationError()
        # Match the SDK's explicit override flags, including Python 3.12,
        # where create_default_context() does not enable partial chains.
        return ssl.create_default_context(cafile=cafile)

    capath = os.environ.get("SSL_CERT_DIR")
    if capath is not None:
        paths = [Path(path) for path in capath.split(os.pathsep) if path.strip()]
        usable = [
            str(path) for path in paths if _is_directory(path) and _hashed_store(path) == "usable"
        ]
        if not usable:
            raise TLSConfigurationError()
        return ssl.create_default_context(capath=os.pathsep.join(usable))

    return None


def _linux_system_context() -> ssl.SSLContext | None:
    paths = _system_paths()
    has_capath = _is_directory(paths.capath)
    if _is_file(paths.cafile):
        # Preserve the paired OpenSSL defaults, not a union with a distro store.
        return _file_context(paths.cafile, capath=paths.capath if has_capath else None)
    if has_capath:
        status = _hashed_store(paths.capath)
        if status == "usable":
            return _directory_context(paths.capath)
        if status == "invalid":
            raise TLSConfigurationError()
    for bundle in paths.distro_bundles:
        if _is_file(bundle):
            return _file_context(bundle)

    # Consider conventional lazy stores not selected by HTTPX2 before declaring
    # the system unconfigured. Without a usable store an existing directory,
    # even an empty scaffold, prevents automatic fallback.
    for capath in paths.additional_capaths:
        if capath != paths.capath and _is_directory(capath):
            status = _hashed_store(capath)
            if status == "usable":
                return _directory_context(capath)
            if status == "invalid":
                raise TLSConfigurationError()
            has_capath = True
    if has_capath:
        raise TLSConfigurationError()
    return None


def _certifi_context() -> ssl.SSLContext:
    cafile = Path(certifi.where())
    if not _is_file(cafile):
        raise TLSConfigurationError()
    return _file_context(cafile)


def resolve_tls(
    policy: Literal["auto", "system", "certifi"], *, trust_env: bool = True
) -> TLSTrust:
    """Select roots before connecting, and never widen trust after a failure."""
    try:
        if trust_env and (context := _env_context()) is not None:
            return TLSTrust(context, "env")
        if policy == "certifi":
            return TLSTrust(_certifi_context(), "certifi")
        if platform.system() != "Linux":
            # Preserve HTTPX2's native macOS and Windows trust. Environment
            # overrides, if allowed, were already validated and handled above.
            return TLSTrust(httpx2.create_ssl_context(trust_env=False), "system")

        context = _linux_system_context()
        if context is not None:
            return TLSTrust(context, "system")
        if policy == "auto":
            return TLSTrust(_certifi_context(), "certifi", fallback=True)
    except (OSError, ValueError):
        # Underlying errors can include private CA paths; do not expose them.
        pass
    raise TLSConfigurationError()


def http_tls_context(*, trust_env: bool = True) -> ssl.SSLContext:
    """Use automatic CA selection for HTTPX2 without changing process defaults."""
    try:
        return resolve_tls("auto", trust_env=trust_env).context
    except TLSConfigurationError:
        raise httpx2.ConnectError("Cannot configure TLS: check the CA store.") from None
