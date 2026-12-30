# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "earthengine-api",
#     "google-auth",
# ]
# ///
"""Google Earth Engine initialization via Application Default Credentials (ADC).

Usage:
    uv run src/gee_auth.py
"""

from __future__ import annotations

import sys

import ee
import google.auth
import google.auth.exceptions

_BANNER = "=" * 80
_EE_SCOPE = "https://www.googleapis.com/auth/earthengine"
_REGISTRATION_KEYWORDS = (
    "not registered",
    "signup",
    "not allowed",
    "registration",
)
_API_DISABLED_KEYWORDS = (
    "earth engine api has not been used",
    "not enabled",
)


def _print_error(title: str, *lines: str) -> None:
    """Prints an ASCII-safe error banner with remediation steps."""
    print(f"\n{_BANNER}")
    print(f"ERROR: {title}")
    for line in lines:
        print(line)
    print(f"{_BANNER}\n")


def _handle_ee_error(error: ee.EEException, project: str | None) -> None:
    """Prints guidance for an Earth Engine initialization error."""
    err_lower = str(error).lower()
    project_id = project or "<YOUR_PROJECT>"

    if any(keyword in err_lower for keyword in _REGISTRATION_KEYWORDS):
        _print_error(
            "Your Google Account or Cloud Project is not registered for Earth Engine.",
            f"Detected Cloud Project: {project_id}",
            f"Details: {error}\n",
            "Register for free Noncommercial / Academic use:",
            f"  https://code.earthengine.google.com/register?project={project_id}\n",
            "Complete registration in your browser, then re-run this script.",
        )
        return

    if any(keyword in err_lower for keyword in _API_DISABLED_KEYWORDS):
        _print_error(
            "Earth Engine API is not enabled on your Google Cloud Project.",
            f"Details: {error}\n",
            "Enable via browser:",
            f"  https://console.cloud.google.com/apis/library/earthengine.googleapis.com?project={project_id}",
            "Or via gcloud CLI:",
            f"  gcloud services enable earthengine.googleapis.com --project={project_id}",
        )
        return

    print(f"\nERROR: Earth Engine initialization failed: {error}\n")


def initialize_ee() -> str | None:
    """Initializes Earth Engine using local Application Default Credentials.

    Returns:
        The initialized Google Cloud project ID on success, or None on failure.
    """
    project: str | None = None
    try:
        credentials, default_project = google.auth.default(scopes=[_EE_SCOPE])
        project = getattr(credentials, "quota_project_id", None) or default_project
        if not project:
            _print_error(
                "No quota project found in Application Default Credentials.",
                "Run this in PowerShell, replacing <YOUR_PROJECT> with your Cloud project ID:",
                "  gcloud auth application-default set-quota-project <YOUR_PROJECT>",
            )
            return None

        ee.Initialize(credentials=credentials, project=project)
    except google.auth.exceptions.DefaultCredentialsError as error:
        _print_error(
            "Missing or invalid Google Cloud Application Default Credentials.",
            f"Details: {error}\n",
            "Run these two commands in PowerShell:",
            "  1. gcloud auth application-default login",
            "  2. gcloud auth application-default set-quota-project <YOUR_PROJECT>",
        )
        return None
    except google.auth.exceptions.RefreshError as error:
        _print_error(
            "Could not refresh Application Default Credentials (expired or revoked).",
            f"Details: {error}\n",
            "Re-authenticate in PowerShell:",
            "  gcloud auth application-default login",
        )
        return None
    except ee.EEException as error:
        _handle_ee_error(error, project)
        return None

    print(f"OK: Earth Engine successfully initialized (Project: {project})")
    return project


if __name__ == "__main__":
    sys.exit(0 if initialize_ee() else 1)
