"""Tests for 10 m lakebed refinement and the refined full_boundaries artifacts (Issue #2)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from src.data import build_boundaries as bb
from src.data.config import DEFAULT_CONFIG_PATH, haversine_km, load_config
from src.data.refine_boundaries import (
    chaikin_smooth,
    load_lake_stacks,
    refine_core_geometry,
    stair_corners_per_km,
    water_year_count,
)

FULL_MANIFEST = Path("data/manifests/full_lakes.csv")
FULL_DIR = Path("data/manifests/full_boundaries")
FULL_GPKG = FULL_DIR / "lakes_boundaries.gpkg"
FULL_CSV = FULL_DIR / "lakes_locked_grid.csv"
FULL_RAW = Path("data/raw/full")
AUDIT_CSV = FULL_DIR / "boundary_audit.csv"
YEARS = (2019, 2021, 2023, 2025)

# Locked export grids (minx, miny, maxx, maxy). The released GeoTIFFs are aligned to exactly these.
LOCKED_BBOX_CHECKSUM = {
    "chennai_ambattur_lake": (405900, 1447960, 407960, 1450320),
    "chennai_porur_lake": (407100, 1439910, 408340, 1441390),
    "guntur_lakaram_lake": (409640, 1906370, 410960, 1907470),
    "guntur_pelluru_lake_ongole": (396690, 1707310, 397880, 1709390),
}

N = 120
TRANSFORM = from_origin(400000.0, 1450000.0 + N * 10, 10.0, 10.0)
LAKE = Point(400500.0, 1450600.0).buffer(300.0)


def _mask(geom: BaseGeometry) -> np.ndarray:
    return rasterize([(geom, 1)], out_shape=(N, N), transform=TRANSFORM, dtype=np.uint8).astype(bool)


def _stack(water: np.ndarray, dw_water: np.ndarray | None = None, built: np.ndarray | None = None) -> np.ndarray:
    """Synthetic (9, H, W) GeoTIFF stack: dry grass everywhere except the given masks."""
    s = np.zeros((9, N, N), dtype=np.float32)
    s[1], s[3] = 0.08, 0.30  # NDWI about -0.58
    s[7] = 2.0
    s[1][water], s[3][water] = 0.10, 0.04  # NDWI about +0.43
    s[7][water if dw_water is None else dw_water] = 0.0
    if built is not None:
        s[7][built] = 6.0
        s[8][built] = 0.9
    return s


def _iou(a: BaseGeometry, b: BaseGeometry) -> float:
    return a.intersection(b).area / a.union(b).area


def test_refinement_extends_incomplete_osm_to_real_waterline() -> None:
    half_osm = LAKE.intersection(box(400000, 1450000, 400500, 1452000))
    core = refine_core_geometry(half_osm, {y: _stack(_mask(LAKE)) for y in YEARS}, TRANSFORM)
    assert core.is_valid
    assert _iou(core, LAKE) > 0.95
    assert stair_corners_per_km(core) == 0.0


def test_dynamic_world_bleed_over_dry_embankment_is_rejected() -> None:
    water = _mask(LAKE)
    bleed = _mask(LAKE.buffer(30.0))
    core = refine_core_geometry(LAKE, {y: _stack(water, dw_water=bleed) for y in YEARS}, TRANSFORM)
    assert core.area == pytest.approx(LAKE.area, rel=0.03)


def test_single_wet_year_needs_jrc_support_and_jrc_never_adds_geometry() -> None:
    wing = box(400750, 1450520, 401000, 1450680).difference(LAKE)
    wet_once = {y: _stack(_mask(LAKE.union(wing) if y == 2019 else LAKE)) for y in YEARS}

    without = refine_core_geometry(LAKE, wet_once, TRANSFORM)
    assert without.intersection(wing).area < 0.15 * wing.area

    jrc = box(400700, 1450500, 401020, 1450700)
    backed = refine_core_geometry(LAKE, wet_once, TRANSFORM, jrc_geom=jrc)
    assert backed.intersection(wing).area > 0.85 * wing.area

    # JRC alone (no 10 m water there in any year) must not move the boundary at all.
    dry = {y: _stack(_mask(LAKE)) for y in YEARS}
    assert refine_core_geometry(LAKE, dry, TRANSFORM, jrc_geom=jrc).equals(
        refine_core_geometry(LAKE, dry, TRANSFORM)
    )


def test_always_built_edge_is_cut_but_later_encroachment_stays_inside() -> None:
    old_block = box(400200, 1450300, 400420, 1450600)
    new_block = box(400560, 1450560, 400700, 1450700)
    stacks = {}
    for year in YEARS:
        built = _mask(old_block.union(new_block) if year >= 2023 else old_block)
        stacks[year] = _stack(_mask(LAKE) & ~built, built=built)
    core = refine_core_geometry(LAKE, stacks, TRANSFORM)
    inside_old = old_block.intersection(LAKE)
    assert core.intersection(inside_old).area < 0.15 * inside_old.area
    assert core.intersection(new_block).area > 0.99 * new_block.area


def test_disconnected_pond_and_thin_canal_are_excluded_and_clip_is_respected() -> None:
    pond = box(401000, 1451000, 401150, 1451150)
    canal = box(400700, 1450590, 401190, 1450610)
    stacks = {y: _stack(_mask(LAKE.union(pond).union(canal))) for y in YEARS}
    core = refine_core_geometry(LAKE, stacks, TRANSFORM)
    assert not core.intersects(pond)
    assert core.bounds[2] < 400900

    allowed = box(400000, 1450000, 400600, 1452000)
    half_osm = LAKE.intersection(box(400000, 1450000, 400500, 1452000))
    clipped = refine_core_geometry(half_osm, stacks, TRANSFORM, allowed_geom=allowed)
    assert clipped.bounds[2] <= 400600 + 1e-6


def test_twin_basins_keep_the_road_between_them_dry() -> None:
    road = box(400470, 1450000, 400510, 1452000)
    basins = LAKE.difference(road)
    core = refine_core_geometry(basins, {y: _stack(_mask(basins)) for y in YEARS}, TRANSFORM)
    assert core.intersection(road).area < 0.15 * road.intersection(LAKE).area


def test_water_year_count_rejects_misaligned_stacks() -> None:
    with pytest.raises(ValueError, match="not aligned"):
        water_year_count({2019: np.zeros((9, 10, 10)), 2021: np.zeros((9, 10, 11))})


def test_chaikin_barely_moves_long_straight_shorelines() -> None:
    square = box(0, 0, 1000, 1000)
    smooth = chaikin_smooth(square, 30.0, 2)
    assert smooth.area == pytest.approx(square.area, rel=1e-3)
    assert smooth.hausdorff_distance(square) < 12.0


def test_stair_metric_separates_pixel_outlines_from_smooth_ones() -> None:
    stairs = [(0.0, 0.0)]
    for i in range(20):
        stairs += [(30.0 * (i + 1), 30.0 * i), (30.0 * (i + 1), 30.0 * (i + 1))]
    assert stair_corners_per_km(Polygon([*stairs, (0.0, 600.0)])) > 10.0
    assert stair_corners_per_km(LAKE) == 0.0


# ---------------------------------------------------------------------------
# Committed full_boundaries artifacts
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def layers() -> dict[str, gpd.GeoDataFrame]:
    return {
        name: gpd.read_file(FULL_GPKG, layer=name).set_index("lake_id")
        for name in ("osm_lake", "core_lake", "jrc_historical", "buffered_roi")
    }


def test_full_layers_present_valid_and_projected(layers: dict[str, gpd.GeoDataFrame]) -> None:
    assert {str(n) for n, _ in pyogrio.list_layers(FULL_GPKG)} == set(layers)
    ids = set(pd.read_csv(FULL_CSV)["lake_id"])
    assert len(ids) == 28
    for name, gdf in layers.items():
        assert gdf.crs is not None and gdf.crs.to_string() == "EPSG:32644", name
        assert set(gdf.index) == ids, name
        assert gdf.geometry.is_valid.all() and (~gdf.geometry.is_empty).all(), name


def test_full_core_is_smooth_while_jrc_reference_is_blocky(layers: dict[str, gpd.GeoDataFrame]) -> None:
    for lake_id, core in layers["core_lake"].geometry.items():
        assert stair_corners_per_km(core) < 0.5, lake_id
    assert min(stair_corners_per_km(g) for g in layers["jrc_historical"].geometry) > 3.0


def test_full_core_area_and_osm_agreement(layers: dict[str, gpd.GeoDataFrame]) -> None:
    grid = pd.read_csv(FULL_CSV).set_index("lake_id")
    for lake_id, core in layers["core_lake"].geometry.items():
        osm = layers["osm_lake"].geometry[lake_id]
        assert core.area / 1e4 == pytest.approx(grid.loc[lake_id, "core_area_ha"], abs=0.01)
        assert core.area / 1e4 >= 5.0
        # Refinement may trim built edges and add missed water, but must stay the same lake.
        assert core.intersection(osm).area >= 0.85 * osm.area, lake_id
        assert core.area <= 1.25 * osm.area, lake_id


def test_full_buffer_is_100m_and_fits_unchanged_locked_grid(layers: dict[str, gpd.GeoDataFrame]) -> None:
    grid = pd.read_csv(FULL_CSV).set_index("lake_id")
    for lake_id, row in grid.iterrows():
        bbox = (row["bbox_minx"], row["bbox_miny"], row["bbox_maxx"], row["bbox_maxy"])
        assert all(v % 10 == 0 for v in bbox)
        assert row["width_px"] >= 64 and row["height_px"] >= 64
        roi = layers["buffered_roi"].geometry[lake_id]
        assert box(*bbox).covers(roi), lake_id
        expected = layers["core_lake"].geometry[lake_id].buffer(100.0)
        assert roi.symmetric_difference(expected).area < 1e-3 * expected.area, lake_id
    for lake_id, bbox in LOCKED_BBOX_CHECKSUM.items():
        row = grid.loc[lake_id]
        assert (row["bbox_minx"], row["bbox_miny"], row["bbox_maxx"], row["bbox_maxy"]) == bbox


def test_full_split_hygiene_zero_leakage(layers: dict[str, gpd.GeoDataFrame]) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    manifest = pd.read_csv(FULL_MANIFEST)
    core = layers["core_lake"]
    train, test = core[core["split"] == "train"], core[core["split"] == "test"]
    assert (len(train), len(test)) == (23, 5)
    assert set(train.index).isdisjoint(test.index)
    assert dict(zip(manifest["lake_id"], manifest["split"])) == core["split"].to_dict()
    assert not any("kolleru" in f"{i} {n}".lower() for i, n in core["name"].items())
    # No two refined lakes may overlap, within or across splits.
    geoms = list(core.geometry)
    assert not any(a.intersects(b) for i, a in enumerate(geoms) for b in geoms[i + 1 :])
    geo = cfg["geography"]
    for _, row in manifest[manifest["split"] == "test"].iterrows():
        d = haversine_km(row["lat"], row["lon"], geo["test_center_lat"], geo["test_center_lon"])
        assert d <= 200.0


def test_audit_table_covers_every_lake() -> None:
    audit = pd.read_csv(AUDIT_CSV)
    grid = pd.read_csv(FULL_CSV)
    assert set(audit["lake_id"]) == set(grid["lake_id"])
    assert audit["finding"].str.len().gt(10).all()
    merged = audit.merge(grid[["lake_id", "core_area_ha"]], on="lake_id")
    assert (merged["core_ha"] - merged["core_area_ha"]).abs().max() <= 0.06


def test_refine_cli_is_idempotent_on_real_rasters(tmp_path: Path) -> None:
    if not FULL_RAW.is_dir():
        pytest.skip("data/raw/full not present")
    lake_ids = ["chennai_velachery_lake", "guntur_lakaram_lake"]
    manifest = pd.read_csv(FULL_MANIFEST)
    manifest[manifest["lake_id"].isin(lake_ids)].to_csv(tmp_path / "lakes.csv", index=False)
    grid = pd.read_csv(FULL_CSV)
    grid = grid[grid["lake_id"].isin(lake_ids)]
    grid.to_csv(tmp_path / "lakes_locked_grid.csv", index=False)
    for layer, _ in pyogrio.list_layers(FULL_GPKG):
        gdf = gpd.read_file(FULL_GPKG, layer=layer)
        gdf[gdf["lake_id"].isin(lake_ids)].to_file(tmp_path / "lakes_boundaries.gpkg", layer=layer)

    argv = ["--refine-only", "--manifest", str(tmp_path / "lakes.csv")]
    assert bb.main([*argv, "--raw-dir", str(FULL_RAW), "--out-dir", str(tmp_path)]) == 0
    again = pd.read_csv(tmp_path / "lakes_locked_grid.csv")
    pd.testing.assert_frame_equal(again, grid.reset_index(drop=True))
    with pytest.raises(SystemExit):
        bb.main([*argv, "--out-dir", str(tmp_path)])


def test_real_rasters_stay_aligned_with_locked_grid() -> None:
    if not FULL_RAW.is_dir():
        pytest.skip("data/raw/full not present")
    for row in pd.read_csv(FULL_CSV).to_dict("records"):
        stacks, _ = load_lake_stacks(FULL_RAW / row["lake_id"], YEARS, row)
        assert set(stacks) == set(YEARS), row["lake_id"]
