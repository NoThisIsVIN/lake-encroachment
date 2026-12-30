"""Unit and artifact tests for Stage 1 (config guardrails, manifest rules, pilot boundaries)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from src.data.build_boundaries import validate_manifest
from src.data.config import DEFAULT_CONFIG_PATH, load_config

PILOT_MANIFEST = Path("data/manifests/pilot_lakes.csv")
PILOT_OUT_DIR = Path("data/manifests/pilot_boundaries")
PILOT_GPKG = PILOT_OUT_DIR / "lakes_boundaries.gpkg"
PILOT_CSV = PILOT_OUT_DIR / "lakes_locked_grid.csv"
PILOT_MAP = PILOT_OUT_DIR / "pilot_lakes_map.html"


def test_config_guardrails() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg["gee_collections"]["sentinel2_sr"] == "COPERNICUS/S2_SR_HARMONIZED"
    assert cfg["gee_collections"]["cloud_score_plus"] == "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
    assert cfg["gee_collections"]["dynamic_world"] == "GOOGLE/DYNAMICWORLD/V1"
    assert cfg["gee_collections"]["open_buildings_temporal"] == (
        "GOOGLE/Research/open-buildings-temporal/v1"
    )
    assert cfg["imagery"]["crs"] == "EPSG:32644"
    assert cfg["imagery"]["scale_m"] == 10

    # Ensure no deprecated COPERNICUS/S2 (exact) or QA60 tokens exist
    for section in (cfg["gee_collections"], cfg["imagery"]):
        for value in section.values():
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, str):
                    assert item.strip() != "COPERNICUS/S2"
                    assert "QA60" not in item.upper()


def test_manifest_rejects_kolleru() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    bad_df = pd.DataFrame(
        [
            {
                "lake_id": "guntur_kolleru_lake",
                "name": "Kolleru Lake",
                "region": "guntur_200km",
                "split": "test",
                "lat": 16.62,
                "lon": 81.20,
                "osm_ids": "",
                "search_radius_m": 5000,
                "source": "osm",
                "notes": "Should be rejected",
            }
        ]
    )
    with pytest.raises(ValueError, match="(?i)kolleru"):
        validate_manifest(bad_df, cfg)


def test_manifest_rejects_test_lake_outside_200km() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    far_df = pd.DataFrame(
        [
            {
                "lake_id": "chennai_far_test",
                "name": "Far Away Lake",
                "region": "guntur_200km",
                "split": "test",
                "lat": 13.08,
                "lon": 80.27,
                "osm_ids": "",
                "search_radius_m": 2000,
                "source": "osm",
                "notes": "~360 km from Guntur; should fail 200 km check",
            }
        ]
    )
    with pytest.raises(ValueError, match="200.0 km"):
        validate_manifest(far_df, cfg)


def test_pilot_manifest_hygiene() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    df = pd.read_csv(PILOT_MANIFEST)
    validate_manifest(df, cfg)
    assert len(df) == 3
    assert df["lake_id"].is_unique
    assert ((df["region"] == "chennai") & (df["split"] == "train")).sum() == 2
    assert ((df["region"] == "guntur_200km") & (df["split"] == "test")).sum() == 1
    assert set(df.loc[df["split"] == "train", "lake_id"]).isdisjoint(
        set(df.loc[df["split"] == "test", "lake_id"])
    )


def test_pilot_boundary_artifacts_and_alignment() -> None:
    assert PILOT_GPKG.exists(), f"Missing {PILOT_GPKG}"
    assert PILOT_CSV.exists(), f"Missing {PILOT_CSV}"
    assert PILOT_MAP.exists(), f"Missing {PILOT_MAP}"
    assert PILOT_MAP.stat().st_size > 1000

    grid_df = pd.read_csv(PILOT_CSV)
    assert len(grid_df) == 3
    assert grid_df["lake_id"].is_unique

    for layer in ("osm_lake", "core_lake", "buffered_roi"):
        gdf = gpd.read_file(PILOT_GPKG, layer=layer)
        assert len(gdf) == 3
        assert gdf.crs is not None and gdf.crs.to_string() == "EPSG:32644"
        assert (~gdf.geometry.is_empty).all()
        assert gdf.geometry.is_valid.all()

    core_gdf = gpd.read_file(PILOT_GPKG, layer="core_lake")
    buf_gdf = gpd.read_file(PILOT_GPKG, layer="buffered_roi")
    assert (core_gdf["core_area_ha"] >= 5.0).all()

    for _, row in buf_gdf.iterrows():
        minx = row["bbox_minx"]
        miny = row["bbox_miny"]
        maxx = row["bbox_maxx"]
        maxy = row["bbox_maxy"]
        assert minx % 10 == 0
        assert miny % 10 == 0
        assert maxx % 10 == 0
        assert maxy % 10 == 0
        assert row["width_px"] >= 64
        assert row["height_px"] >= 64
        assert int(round((maxx - minx) / 10)) == int(row["width_px"])
        assert int(round((maxy - miny) / 10)) == int(row["height_px"])

        locked_box = box(minx, miny, maxx, maxy)
        assert locked_box.covers(row.geometry), (
            f"Locked bbox does not fully cover buffered ROI for {row['lake_id']}"
        )
