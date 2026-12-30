"""Configuration loader and guardrail validator for the lake encroachment pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/project_config.yaml")

_REQUIRED_S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
_REQUIRED_CRS = "EPSG:32644"
_REQUIRED_SCALE_M = 10


def _validate_no_deprecated_tokens(section: dict[str, Any], section_name: str) -> None:
    """Reject deprecated COPERNICUS/S2 (exact) and QA60 references in config values."""
    for key, value in section.items():
        items = value if isinstance(value, list) else [value]
        for item in items:
            if not isinstance(item, str):
                continue
            token = item.strip()
            if token == "COPERNICUS/S2":
                raise ValueError(
                    f"Deprecated collection 'COPERNICUS/S2' forbidden in "
                    f"{section_name}.{key}; use '{_REQUIRED_S2_COLLECTION}'."
                )
            if "QA60" in token.upper():
                raise ValueError(
                    f"Deprecated cloud mask 'QA60' forbidden in {section_name}.{key}; "
                    "use Cloud Score+ ('cs_cdf')."
                )


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load project YAML config and enforce mandatory repository guardrails.

    Args:
        path: Path to project_config.yaml.

    Returns:
        Validated configuration dictionary.
    """
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config format in {cfg_path}")

    collections = cfg.get("gee_collections", {})
    imagery = cfg.get("imagery", {})

    _validate_no_deprecated_tokens(collections, "gee_collections")
    _validate_no_deprecated_tokens(imagery, "imagery")

    s2 = collections.get("sentinel2_sr")
    if s2 != _REQUIRED_S2_COLLECTION:
        raise ValueError(
            f"gee_collections.sentinel2_sr must be '{_REQUIRED_S2_COLLECTION}', got {s2!r}."
        )

    crs = imagery.get("crs")
    if crs != _REQUIRED_CRS:
        raise ValueError(f"imagery.crs must be '{_REQUIRED_CRS}', got {crs!r}.")

    scale_m = imagery.get("scale_m")
    if scale_m != _REQUIRED_SCALE_M:
        raise ValueError(
            f"imagery.scale_m must be {_REQUIRED_SCALE_M}, got {scale_m!r}."
        )

    return cfg


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    earth_radius_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * earth_radius_km * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
