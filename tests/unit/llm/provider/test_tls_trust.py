"""Exercise TLS policy against synthetic stores without using host trust."""

from __future__ import annotations

import os
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from fast_agent.llm.provider import tls_trust
from fast_agent.llm.provider.tls_errors import ProviderTLSConfigurationError

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal


@dataclass(frozen=True)
class Root:
    bundle: Path
    der: bytes
    server: ssl.SSLContext


def _root(tmp_path: Path, name: str) -> Root:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(True, False, False, False, False, True, True, False, False), True
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), False)
        .sign(key, hashes.SHA256())
    )
    bundle = tmp_path / f"{name}.pem"
    bundle.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    keyfile = tmp_path / f"{name}.key"
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(bundle, keyfile)
    return Root(bundle, cert.public_bytes(serialization.Encoding.DER), server)


def _handshake(client_context: ssl.SSLContext, server_context: ssl.SSLContext) -> None:
    """Verify a real handshake over memory BIOs without opening a socket."""
    client_in, client_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    server_in, server_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = client_context.wrap_bio(client_in, client_out, server_hostname="localhost")
    server = server_context.wrap_bio(server_in, server_out, server_side=True)
    for _ in range(10):
        completed = 0
        for peer, output, incoming in (
            (client, client_out, server_in),
            (server, server_out, client_in),
        ):
            try:
                peer.do_handshake()
                completed += 1
            except ssl.SSLWantReadError:
                pass
            incoming.write(output.read())
        if completed == 2:
            return
    pytest.fail("TLS handshake did not finish")


@dataclass(frozen=True)
class Stores:
    paths: tls_trust._SystemPaths
    private: Root
    packaged: Root


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Stores:
    paths = tls_trust._SystemPaths(
        cafile=tmp_path / "compiled.pem",
        capath=tmp_path / "compiled-certs",
        distro_bundles=(tmp_path / "distro.pem",),
        additional_capaths=(tmp_path / "distro-certs",),
    )
    private = _root(tmp_path, "private-root")
    packaged = _root(tmp_path, "packaged-root")
    monkeypatch.setattr(tls_trust, "_system_paths", lambda: paths)
    monkeypatch.setattr(tls_trust, "platform", SimpleNamespace(system=lambda: "Linux"))
    monkeypatch.setattr(tls_trust.certifi, "where", lambda: str(packaged.bundle))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    return Stores(paths, private, packaged)


def _install_hashed_ca(path: Path, root: Root) -> None:
    path.mkdir()
    # OpenSSL subject_hash for the fixture's fixed CN=private-root.
    (path / "4014abe4.0").symlink_to(root.bundle)


@pytest.mark.parametrize("location", ["compiled", "distro"])
def test_system_bundle_keeps_only_system_roots(stores: Stores, location: str) -> None:
    bundle = stores.paths.cafile if location == "compiled" else stores.paths.distro_bundles[0]
    if location == "distro":
        # A scaffold without hash entries does not shadow a usable distro bundle.
        stores.paths.capath.mkdir()
    bundle.write_bytes(stores.private.bundle.read_bytes())
    trust = tls_trust.resolve_provider_tls("auto")
    assert trust.source == "system" and not trust.fallback
    assert trust.context.get_ca_certs(binary_form=True) == [stores.private.der]
    _handshake(trust.context, stores.private.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(trust.context, stores.packaged.server)


@pytest.mark.parametrize("location", ["compiled", "conventional"])
def test_hashed_only_system_store_is_loaded_lazily(stores: Stores, location: str) -> None:
    directory = (
        stores.paths.capath if location == "compiled" else stores.paths.additional_capaths[0]
    )
    _install_hashed_ca(directory, stores.private)

    trust = tls_trust.resolve_provider_tls("system")
    assert trust.source == "system" and not trust.fallback
    assert trust.context.get_ca_certs() == []
    _handshake(trust.context, stores.private.server)


def test_positive_absence_falls_back_only_under_auto(stores: Stores) -> None:
    before = os.environ.copy()
    trust = tls_trust.resolve_provider_tls("auto")
    assert trust.source == "certifi" and trust.fallback
    assert trust.context.verify_mode == ssl.CERT_REQUIRED
    assert trust.context.check_hostname
    assert trust.context.verify_flags & ssl.VERIFY_X509_STRICT
    assert trust.context.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN
    assert trust.context.get_ca_certs(binary_form=True) == [stores.packaged.der]
    _handshake(trust.context, stores.packaged.server)
    assert not stores.paths.cafile.exists() and not stores.paths.capath.exists()
    assert os.environ == before
    with pytest.raises(ProviderTLSConfigurationError):
        tls_trust.resolve_provider_tls("system")


@pytest.mark.parametrize("layout", ["empty", "unhashed", "malformed", "dangling"])
def test_ambiguous_system_store_does_not_fall_back(stores: Stores, layout: str) -> None:
    paths = stores.paths
    if layout == "malformed":
        paths.cafile.write_text("not a CA bundle")
    elif layout == "dangling":
        paths.cafile.symlink_to(paths.cafile.with_suffix(".missing"))
    else:
        directory = paths.additional_capaths[0]
        directory.mkdir()
        if layout == "unhashed":
            (directory / "root.pem").write_bytes(stores.private.bundle.read_bytes())

    with pytest.raises(ProviderTLSConfigurationError):
        tls_trust.resolve_provider_tls("auto")


def test_dangling_ancestor_prevents_fallback(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = stores.paths.cafile.parent / "dangling-dir"
    directory.symlink_to(directory.with_suffix(".missing"), target_is_directory=True)
    paths = replace(stores.paths, distro_bundles=(directory / "bundle.pem",))
    monkeypatch.setattr(tls_trust, "_system_paths", lambda: paths)

    with pytest.raises(ProviderTLSConfigurationError):
        tls_trust.resolve_provider_tls("auto")


@pytest.mark.parametrize("entry", ["broken", "malformed", "uppercase", "nonzero"])
def test_unusable_hashed_store_cannot_be_bypassed(stores: Stores, entry: str) -> None:
    directory = stores.paths.capath
    directory.mkdir()
    stores.paths.distro_bundles[0].write_bytes(stores.packaged.bundle.read_bytes())
    if entry == "broken":
        (directory / "4014abe4.0").symlink_to(directory / "missing.pem")
    elif entry == "malformed":
        (directory / "4014abe4.0").write_text("not a CA certificate")
    else:
        name = "4014ABE4.0" if entry == "uppercase" else "4014abe4.1"
        (directory / name).symlink_to(stores.private.bundle)
    with pytest.raises(ProviderTLSConfigurationError):
        tls_trust.resolve_provider_tls("auto")


def test_certifi_explicitly_replaces_system_roots_and_policies_remain_isolated(
    stores: Stores,
) -> None:
    stores.paths.cafile.write_bytes(stores.private.bundle.read_bytes())
    with ThreadPoolExecutor(max_workers=2) as pool:
        public = pool.submit(tls_trust.resolve_provider_tls, "certifi")
        private = pool.submit(tls_trust.resolve_provider_tls, "system")
        packaged = public.result()
        system = private.result()

    assert packaged.source == "certifi" and not packaged.fallback
    assert packaged.context.get_ca_certs(binary_form=True) == [stores.packaged.der]
    assert system.context.get_ca_certs(binary_form=True) == [stores.private.der]
    assert packaged.context is not system.context


@pytest.mark.parametrize("policy", ["auto", "system", "certifi"])
def test_env_ca_file_beats_policy_and_ca_directory(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, policy: Literal["auto", "system", "certifi"]
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(stores.private.bundle))
    monkeypatch.setenv("SSL_CERT_DIR", "")
    trust = tls_trust.resolve_provider_tls(policy)
    assert trust.source == "env" and not trust.fallback
    assert (
        trust.context.verify_flags
        == ssl.create_default_context(cafile=stores.private.bundle).verify_flags
    )
    assert trust.context.get_ca_certs(binary_form=True) == [stores.private.der]


def test_env_ca_directory_path_list(stores: Stores, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_hashed_ca(stores.paths.capath, stores.private)
    monkeypatch.setenv(
        "SSL_CERT_DIR",
        os.pathsep.join((str(stores.paths.additional_capaths[0]), str(stores.paths.capath))),
    )
    trust = tls_trust.resolve_provider_tls("certifi")
    assert trust.source == "env" and not trust.fallback
    assert (
        trust.context.verify_flags
        == ssl.create_default_context(cafile=stores.private.bundle).verify_flags
    )
    _handshake(trust.context, stores.private.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(trust.context, stores.packaged.server)


@pytest.mark.parametrize("name", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
@pytest.mark.parametrize("value", ["", "sensitive-missing-path"])
def test_invalid_env_override_never_falls_back(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ProviderTLSConfigurationError) as exc:
        tls_trust.resolve_provider_tls("certifi")
    assert "sensitive-missing-path" not in str(exc.value)

    trust = tls_trust.resolve_provider_tls("auto", trust_env=False)
    assert trust.source == "certifi" and trust.fallback


def test_isolated_system_policy_ignores_ambient_trust(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores.paths.cafile.write_bytes(stores.private.bundle.read_bytes())
    monkeypatch.setenv("SSL_CERT_FILE", str(stores.packaged.bundle))

    trust = tls_trust.resolve_provider_tls("system", trust_env=False)
    assert trust.source == "system"
    assert trust.context.get_ca_certs(binary_form=True) == [stores.private.der]


@pytest.mark.parametrize("policy", ["auto", "certifi"])
@pytest.mark.parametrize("layout", ["missing", "malformed"])
def test_unloadable_packaged_bundle_is_configuration_error(
    stores: Stores, policy: Literal["auto", "certifi"], layout: str
) -> None:
    if layout == "missing":
        stores.packaged.bundle.unlink()
    else:
        stores.packaged.bundle.write_text("not a CA bundle")
    with pytest.raises(ProviderTLSConfigurationError):
        tls_trust.resolve_provider_tls(policy)


def test_native_system_context_is_preserved(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tls_trust, "platform", SimpleNamespace(system=lambda: "Darwin"))
    native_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def native_helper(*, trust_env: bool) -> ssl.SSLContext:
        assert not trust_env
        return native_context

    monkeypatch.setattr(tls_trust.httpx2, "create_ssl_context", native_helper)
    assert tls_trust.resolve_provider_tls("auto").context is native_context


@pytest.mark.parametrize("operation", ["lstat", "scandir"])
def test_inaccessible_store_is_not_absent(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    stores.paths.capath.mkdir()

    def fail(*args: object, **kwargs: object) -> None:
        raise PermissionError("private path")

    if operation == "lstat":
        monkeypatch.setattr(type(stores.paths.cafile), "lstat", fail)
    else:
        monkeypatch.setattr(tls_trust.os, "scandir", fail)
    with pytest.raises(ProviderTLSConfigurationError):
        tls_trust.resolve_provider_tls("auto")
