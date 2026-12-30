"""Validation and unit tests for Stage 1 Phase-2 full lake manifest (data/manifests/full_lakes.csv)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import box

from src.data.build_boundaries import validate_manifest
from src.data.config import DEFAULT_CONFIG_PATH, haversine_km, load_config
from src.data.discover_lakes import (
    MANIFEST_COLUMNS,
    PILOT_REQUIRED_SPLITS,
    check_disjoint_geometries,
    format_discovery_note,
    has_forbidden_water_keyword,
    validate_full_manifest_rules,
)

PILOT_MANIFEST = Path("data/manifests/pilot_lakes.csv")
FULL_MANIFEST = Path("data/manifests/full_lakes.csv")


def test_full_manifest_exists_and_matches_pilot_schema() -> None:
    assert FULL_MANIFEST.exists(), f"Missing {FULL_MANIFEST}"
    pilot_df = pd.read_csv(PILOT_MANIFEST)
    full_df = pd.read_csv(FULL_MANIFEST)

    assert list(full_df.columns) == list(pilot_df.columns)
    assert list(full_df.columns) == MANIFEST_COLUMNS


def test_full_manifest_counts_and_splits() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    df = pd.read_csv(FULL_MANIFEST)

    validate_manifest(df, cfg)
    validate_full_manifest_rules(df, cfg)

    assert 25 <= len(df) <= 30, f"Expected 25-30 lakes, got {len(df)}"

    test_mask = (df["split"] == "test") & (df["region"] == "guntur_200km")
    train_mask = (df["split"] == "train") & (df["region"] == "chennai")
    assert int(test_mask.sum()) == 5
    assert int(train_mask.sum()) == len(df) - 5
    assert 20 <= int(train_mask.sum()) <= 25


def test_full_manifest_hygiene_exclusions_and_pilot_preservation() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    pilot_df = pd.read_csv(PILOT_MANIFEST)
    df = pd.read_csv(FULL_MANIFEST)

    assert df["lake_id"].is_unique
    train_ids = set(df.loc[df["split"] == "train", "lake_id"])
    test_ids = set(df.loc[df["split"] == "test", "lake_id"])
    assert train_ids.isdisjoint(test_ids)

    # Zero Kolleru or forbidden water types
    for _, row in df.iterrows():
        hay = f"{row['lake_id']} {row['name']}"
        assert "kolleru" not in hay.lower()
        assert not has_forbidden_water_keyword(hay), f"Forbidden keyword in {hay!r}"

    # All pilot lakes preserved with identical split, region, and osm_ids
    full_by_id = df.set_index("lake_id")
    for _, prow in pilot_df.iterrows():
        pid = str(prow["lake_id"])
        assert pid in full_by_id.index, f"Missing pilot lake {pid}"
        frow = full_by_id.loc[pid]
        assert frow["split"] == prow["split"]
        assert frow["region"] == prow["region"]
        assert str(frow["osm_ids"]).strip() == str(prow["osm_ids"]).strip()

    for pid, (req_region, req_split) in PILOT_REQUIRED_SPLITS.items():
        assert full_by_id.loc[pid, "region"] == req_region
        assert full_by_id.loc[pid, "split"] == req_split

    # All osm_ids non-empty, well-formed, and globally unique across rows
    seen_osm: set[str] = set()
    for _, row in df.iterrows():
        raw = "" if pd.isna(row["osm_ids"]) else str(row["osm_ids"]).strip()
        assert raw, f"Empty osm_ids for {row['lake_id']}"
        for tok in raw.split(";"):
            tok = tok.strip().lower()
            assert "/" in tok
            el_type, el_id = tok.split("/", 1)
            assert el_type in {"way", "relation"}
            assert el_id.isdigit()
            assert tok not in seen_osm, f"Duplicate OSM ID {tok}"
            seen_osm.add(tok)

        assert float(row["search_radius_m"]) >= 1000.0
        assert not pd.isna(row["notes"]) and len(str(row["notes"]).strip()) >= 20

    # All 5 held-out Guntur test lakes strictly <= 200 km from Guntur center and away from Kolleru
    c_lat = float(cfg["geography"]["test_center_lat"])
    c_lon = float(cfg["geography"]["test_center_lon"])
    max_r = float(cfg["geography"]["test_radius_km"])
    for _, row in df[df["split"] == "test"].iterrows():
        dist_guntur = haversine_km(float(row["lat"]), float(row["lon"]), c_lat, c_lon)
        dist_kolleru = haversine_km(float(row["lat"]), float(row["lon"]), 16.62, 81.20)
        assert dist_guntur <= max_r, f"{row['lake_id']} is {dist_guntur:.1f} km from Guntur"
        assert dist_kolleru >= 25.0, f"{row['lake_id']} is too close to Kolleru ({dist_kolleru:.1f} km)"


def test_discovery_helpers_unit() -> None:
    assert has_forbidden_water_keyword("Kolleru Lake")
    assert has_forbidden_water_keyword("Coastal Aquaculture Fishpond")
    assert not has_forbidden_water_keyword("Pullareddy Cheruvu (Suryapet)")

    # Disjoint geometries pass; overlapping geometries raise ValueError
    check_disjoint_geometries({"a": box(0, 0, 100, 100), "b": box(200, 200, 300, 300)})
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint_geometries({"a": box(0, 0, 100, 100), "b": box(50, 50, 150, 150)})

    note = format_discovery_note(
        role_summary="Urban lake",
        core_area_ha=45.2,
        jrc_area_ha=41.0,
        jrc_occ_water=34.6,
        ob_gain_buf_ha=1.25,
        dw_built_gain_ha=2.50,
        veg_max_frac=0.40,
        wat_span_frac=0.35,
    )
    assert "core=45.2ha" in note
    assert "occ=35%" in note
    assert "ob17->23=+1.25ha" in note


def test_validate_full_manifest_rules_rejects_bad_test_count() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    df = pd.read_csv(FULL_MANIFEST)
    bad = df[df["lake_id"] != "guntur_pelluru_lake_ongole"].copy()
    with pytest.raises(ValueError, match="Expected exactly 5 test lakes"):
        validate_full_manifest_rules(bad, cfg)
