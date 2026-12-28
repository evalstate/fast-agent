"""Cloud project selection and ADC readiness, without importing the GenAI SDK."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from fast_agent.config import GoogleVertexSettings
from fast_agent.llm.provider_types import Provider
from fast_agent.utils.action_normalization import normalize_action_token
from fast_agent.utils.text import strip_str_to_none

_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

ANTHROPIC_VERTEX_MODEL_GARDEN_GUIDANCE = (
    "Enable the Claude model you want to use in Google Cloud's Vertex AI Model Garden "
    "for the selected project and use a supported location."
)


def vertex_provider_from_token(token: str) -> Provider | None:
    normalized = normalize_action_token(token)
    if normalized in {"google-vertex", "googlevertex"}:
        return Provider.GOOGLE_VERTEX
    if normalized in {"anthropic-vertex", "anthropicvertex"}:
        return Provider.ANTHROPIC_VERTEX
    return None


def vertex_diagnostic_name(provider: Provider) -> str:
    return "Google Vertex AI" if provider is Provider.GOOGLE_VERTEX else "Claude on Vertex AI"


@dataclass(frozen=True, slots=True)
class GoogleAdcStatus:
    available: bool
    project_id: str | None = None
    error: Exception | None = None
    credentials: object | None = None


@dataclass(frozen=True, slots=True)
class GoogleVertexDiagnostics:
    project_id: str | None
    project_source: str | None
    location: str
    location_source: str
    adc_available: bool
    gcloud_available: bool
    guidance: str | None
    gcloud_account_active: bool | None = None

    @property
    def ready(self) -> bool:
        """Whether the prerequisites were found, not whether Vertex accepts them."""
        return self.adc_available and self.project_id is not None


def detect_google_adc(*, scoped: bool = True) -> GoogleAdcStatus:
    try:
        import google.auth

        scopes = [_CLOUD_PLATFORM_SCOPE] if scoped else None
        credentials, project_id = google.auth.default(scopes=scopes)
    except Exception as exc:
        return GoogleAdcStatus(available=False, error=exc)

    return GoogleAdcStatus(
        available=True,
        project_id=strip_str_to_none(project_id),
        credentials=credentials,
    )


def _vertex_source(config: object) -> object:
    if isinstance(config, Mapping):
        google = config.get("google")
    else:
        google = getattr(config, "google", None)
    if isinstance(google, Mapping):
        return google.get("vertex_ai")
    return getattr(google, "vertex_ai", None)


def google_vertex_settings(config: object) -> GoogleVertexSettings:
    vertex = _vertex_source(config)
    if vertex is None:
        return GoogleVertexSettings()
    return GoogleVertexSettings.model_validate(vertex)


def google_vertex_legacy_enabled(config: object) -> bool:
    # CLI diagnostics can run on raw YAML before settings validation.
    source = _vertex_source(config)
    if isinstance(source, Mapping):
        return source.get("enabled") is True
    return getattr(source, "enabled", False) is True


def _vertex_project(
    settings: GoogleVertexSettings, adc_project: str | None = None
) -> tuple[str | None, str | None]:
    if settings.project_id:
        return settings.project_id, "google.vertex_ai.project_id"
    for name in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"):
        if project := os.getenv(name):
            return project, name
    if adc_project:
        return adc_project, "ADC"
    return None, None


def vertex_project(settings: GoogleVertexSettings) -> str | None:
    return _vertex_project(settings)[0]


def _vertex_location(settings: GoogleVertexSettings) -> tuple[str, str]:
    if settings.location:
        return settings.location, "google.vertex_ai.location"
    if location := os.getenv("GOOGLE_CLOUD_LOCATION"):
        return location, "GOOGLE_CLOUD_LOCATION"
    return "global", "default"


def vertex_location(settings: GoogleVertexSettings) -> str:
    return _vertex_location(settings)[0]


def google_adc_file() -> Path:
    """Return the well-known Cloud SDK ADC file, without reading it."""
    root = os.getenv("CLOUDSDK_CONFIG")
    if root is not None:
        directory = Path(root)
    elif os.name == "nt":
        appdata = os.getenv("APPDATA")
        directory = Path(appdata if appdata is not None else os.getenv("SystemDrive", "C:") + "\\")
        directory /= "gcloud"
    else:
        directory = Path.home() / ".config" / "gcloud"
    return directory / "application_default_credentials.json"


def google_vertex_intent(config: object) -> bool:
    """Don't start metadata-server discovery on every picker open with no Cloud setup."""
    settings = google_vertex_settings(config)
    if (
        settings.enabled
        or vertex_project(settings)
        or settings.location
        or settings.base_url
        or os.getenv("GOOGLE_CLOUD_LOCATION")
        or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    ):
        return True
    return google_adc_file().is_file()


def google_vertex_ready(
    config: object, *, adc_status: GoogleAdcStatus | None = None
) -> tuple[bool, str | None]:
    if adc_status is None:
        if not google_vertex_intent(config):
            return False, None
        adc_status = detect_google_adc()
    if not adc_status.available:
        return False, "Google ADC not found"
    project, _ = _vertex_project(google_vertex_settings(config), adc_status.project_id)
    if not project:
        return False, "Google Cloud project not found"
    return True, None


def _adc_guidance(gcloud_available: bool) -> str:
    if os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        return (
            "Google ADC could not be loaded. Check that GOOGLE_APPLICATION_CREDENTIALS "
            "points to a readable, valid credential file, or unset it to use other ADC."
        )
    if google_adc_file().is_file():
        if gcloud_available:
            return (
                "The local Cloud SDK ADC file could not be loaded. Check it or run "
                "`gcloud auth application-default login` again."
            )
        return (
            "The local Cloud SDK ADC file could not be loaded. Check it, install the "
            "Google Cloud CLI to log in again, or configure another ADC source."
        )
    if gcloud_available:
        return "No Google ADC found. For local login, run `gcloud auth application-default login`."
    return (
        "No Google ADC found. For local login, add gcloud to PATH or install the Google Cloud CLI. "
        "Alternatively, configure another ADC source."
    )


def _gcloud_account_active(gcloud: str) -> bool | None:
    """Read only the local active-account marker, not an identity or an access token."""
    try:
        result = subprocess.run(
            [gcloud, "auth", "list", "--filter=status:ACTIVE", "--format=value(status)", "--quiet"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    marker = result.stdout.strip()
    if not marker:
        return False
    return True if marker in (b"*", b"ACTIVE") else None


def diagnose_vertex(
    config: object, *, provider: Provider, check_cli_account: bool = False
) -> GoogleVertexDiagnostics:
    """Discover ADC and settings on explicit request, without testing Vertex access."""
    if provider is Provider.ANTHROPIC_VERTEX:
        from fast_agent.llm.provider.anthropic.vertex_config import (
            anthropic_vertex_location_setting,
            anthropic_vertex_project_setting,
        )

        project, project_source = anthropic_vertex_project_setting(config)
        location, location_source = anthropic_vertex_location_setting(config)
        project_setup = "ANTHROPIC_VERTEX_PROJECT_ID or anthropic.vertex_ai.project_id"
    else:
        settings = google_vertex_settings(config)
        project, project_source = _vertex_project(settings)
        location, location_source = _vertex_location(settings)
        project_setup = "GOOGLE_CLOUD_PROJECT or google.vertex_ai.project_id"

    # Scopes are not needed here. Leaving them unset avoids exchanging tokens to
    # resolve project IDs for external account credentials.
    adc = detect_google_adc(scoped=False)
    if project is None and adc.project_id is not None:
        project, project_source = adc.project_id, "ADC"
    gcloud = shutil.which("gcloud")
    account_active = None
    guidance = None
    if not adc.available:
        guidance = _adc_guidance(gcloud is not None)
        if check_cli_account and gcloud:
            account_active = _gcloud_account_active(gcloud)
            if account_active:
                guidance = "Your gcloud CLI login is separate from ADC. " + guidance
    elif project is None:
        guidance = f"No Google Cloud project detected. Set {project_setup}."
    if provider is Provider.ANTHROPIC_VERTEX:
        guidance = " ".join(filter(None, (guidance, ANTHROPIC_VERTEX_MODEL_GARDEN_GUIDANCE)))
    return GoogleVertexDiagnostics(
        project_id=project,
        project_source=project_source,
        location=location,
        location_source=location_source,
        adc_available=adc.available,
        gcloud_available=gcloud is not None,
        gcloud_account_active=account_active,
        guidance=guidance,
    )


def diagnose_google_vertex(
    config: object, *, check_cli_account: bool = False
) -> GoogleVertexDiagnostics:
    return diagnose_vertex(
        config, provider=Provider.GOOGLE_VERTEX, check_cli_account=check_cli_account
    )


def google_vertex_diagnostic_lines(status: GoogleVertexDiagnostics) -> list[str]:
    project = (
        f"{status.project_id} ({status.project_source})"
        if status.project_id is not None
        else "not detected"
    )
    cli = "found" if status.gcloud_available else "not found on PATH"
    if status.gcloud_account_active is not None:
        cli += (
            " · active account configured"
            if status.gcloud_account_active
            else " · no active account"
        )
    lines = [
        f"Google Cloud project: {project}",
        f"Vertex location: {status.location} ({status.location_source})",
        f"Application Default Credentials (ADC): {'found' if status.adc_available else 'unavailable'}",
        f"Google Cloud CLI (gcloud): {cli}",
        "Vertex AI access was not checked.",
    ]
    if status.guidance:
        lines.append(status.guidance)
    return lines
