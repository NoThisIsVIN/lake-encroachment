"""Unit and artifact verification tests for Stage 2 (aligned multi-year GEE imagery export)."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

from src.data.config import DEFAULT_CONFIG_PATH, load_config
from src.data.export_imagery import (
    SUMMARY_COLUMNS,
    _is_valid_existing_tif,
    _write_geotiff_atomic,
    compute_date_window,
    config_for_season,
    compute_tile_specs,
    expected_band_names,
    export_all_imagery,
    make_locked_transform,
)

PILOT_GRID_CSV = Path("data/manifests/pilot_boundaries/lakes_locked_grid.csv")
PILOT_RAW_DIR = Path("data/raw/pilot")
PILOT_SUMMARY_CSV = PILOT_RAW_DIR / "export_summary.csv"
EXPECTED_BANDS = ["B2", "B3", "B4", "B8", "B8A", "B11", "B12", "dw_label", "ob_presence"]
EXPECTED_YEARS = [2019, 2021, 2023, 2025]


def test_date_window_widening() -> None:
    s0, e0 = compute_date_window(2019, "01-15", "03-15", 0)
    assert (s0, e0) == (dt.date(2019, 1, 15), dt.date(2019, 3, 15))

    s15, e15 = compute_date_window(2019, "01-15", "03-15", 15)
    assert (s15, e15) == (dt.date(2018, 12, 31), dt.date(2019, 3, 30))

    s30, e30 = compute_date_window(2025, "01-15", "03-15", 30)
    assert (s30, e30) == (dt.date(2024, 12, 16), dt.date(2025, 4, 14))


def test_season_windows_keep_pinned_collections_and_never_overlap() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    post, pre = config_for_season(cfg, "post_monsoon"), config_for_season(cfg, "pre_monsoon")
    assert post == cfg  # the default season is the existing composite window
    assert pre["gee_collections"] == cfg["gee_collections"]
    assert pre["gee_collections"]["sentinel2_sr"] == "COPERNICUS/S2_SR_HARMONIZED"
    assert pre["gee_collections"]["cloud_score_plus"] == "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
    window = (pre["imagery"]["composite_start_mmdd"], pre["imagery"]["composite_end_mmdd"])
    assert window == ("04-15", "06-15")
    assert cfg["imagery"]["composite_start_mmdd"] == "01-15"  # input is not mutated
    # Even at +/-30 days, summer composites cannot reach back into the post-monsoon window.
    assert compute_date_window(2021, *window, 30)[0] > compute_date_window(2021, "01-15", "03-15")[1]
    with pytest.raises(ValueError, match="Unknown season"):
        config_for_season(cfg, "monsoon")


def test_export_refuses_to_mix_seasons_in_one_directory(tmp_path: Path) -> None:
    bdir = tmp_path / "bounds"
    bdir.mkdir()
    row = {
        "lake_id": "l", "name": "L", "region": "chennai", "split": "train",
        "bbox_minx": 405900.0, "bbox_miny": 1449680.0, "bbox_maxx": 406540.0, "bbox_maxy": 1450320.0,
        "width_px": 64, "height_px": 64, "crs": "EPSG:32644", "scale_m": 10,
    }  # fmt: skip
    pd.DataFrame([row]).to_csv(bdir / "lakes_locked_grid.csv", index=False)
    geom = box(405900.0, 1449680.0, 406540.0, 1450320.0)
    gpd.GeoDataFrame([{"lake_id": "l", "geometry": geom}], crs="EPSG:32644").to_file(
        bdir / "lakes_boundaries.gpkg", layer="buffered_roi", driver="GPKG"
    )
    # Released GeoTIFFs carry no season tag and count as post-monsoon.
    _write_geotiff_atomic(
        out_path=tmp_path / "raw" / "l" / "2021.tif",
        array=np.full((9, 64, 64), 0.15, dtype=np.float32),
        crs="EPSG:32644",
        transform=make_locked_transform(405900.0, 1450320.0, 10.0),
        band_names=EXPECTED_BANDS,
        tags={"window_start": "2021-01-15"},
    )
    kwargs = {"boundaries_dir": bdir, "out_dir": tmp_path / "raw", "years": [2021]}
    with patch("src.data.export_imagery.initialize_ee", side_effect=AssertionError("no GEE call")):
        summary = export_all_imagery(**kwargs)
        assert summary["status"].tolist() == ["skipped_existing"]
        with pytest.raises(ValueError, match="separate --out-dir"):
            export_all_imagery(**kwargs, season="pre_monsoon")


def test_tile_specs_cover_large_grid_without_gaps_or_overlap() -> None:
    minx, maxy = 400000.0, 1450000.0
    width_px, height_px = 1100, 600
    tiles = compute_tile_specs(
        bbox_minx=minx,
        bbox_maxy=maxy,
        width_px=width_px,
        height_px=height_px,
        scale_m=10.0,
        tile_size_px=512,
    )
    # ceil(1100/512) * ceil(600/512) = 3 * 2 = 6 tiles
    assert len(tiles) == 6

    coverage = np.zeros((height_px, width_px), dtype=np.int32)
    for t in tiles:
        assert t.width <= 512 and t.height <= 512
        assert t.translate_x == pytest.approx(minx + t.col_start * 10.0)
        assert t.translate_y == pytest.approx(maxy - t.row_start * 10.0)
        coverage[t.row_start : t.row_start + t.height, t.col_start : t.col_start + t.width] += 1

    assert np.all(coverage == 1)


def test_expected_band_names_and_locked_transform() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert expected_band_names(cfg) == EXPECTED_BANDS

    transform = make_locked_transform(405900.0, 1450320.0, 10.0)
    assert transform == Affine(10.0, 0.0, 405900.0, 0.0, -10.0, 1450320.0)


def test_existing_tif_validator(tmp_path: Path) -> None:
    tif_path = tmp_path / "2023.tif"
    transform = make_locked_transform(405900.0, 1450320.0, 10.0)
    arr = np.full((9, 16, 16), 0.15, dtype=np.float32)
    arr[7] = 0.0
    arr[8] = 0.25
    _write_geotiff_atomic(
        out_path=tif_path,
        array=arr,
        crs="EPSG:32644",
        transform=transform,
        band_names=EXPECTED_BANDS,
        tags={"window_start": "2023-01-15", "window_end": "2023-03-15"},
    )

    ok, cov, tags = _is_valid_existing_tif(
        tif_path=tif_path,
        expected_width=16,
        expected_height=16,
        expected_crs="EPSG:32644",
        expected_transform=transform,
        band_names=EXPECTED_BANDS,
        expect_open_buildings=True,
    )
    assert ok is True
    assert cov == pytest.approx(1.0)
    assert tags["window_start"] == "2023-01-15"

    # Reject if Open Buildings is expected to be NaN (year > 2023)
    ok_2025, _, _ = _is_valid_existing_tif(
        tif_path=tif_path,
        expected_width=16,
        expected_height=16,
        expected_crs="EPSG:32644",
        expected_transform=transform,
        band_names=EXPECTED_BANDS,
        expect_open_buildings=False,
    )
    assert ok_2025 is False


def test_pilot_export_summary_complete() -> None:
    assert PILOT_SUMMARY_CSV.exists(), f"Missing {PILOT_SUMMARY_CSV}"
    grid_df = pd.read_csv(PILOT_GRID_CSV)
    summary_df = pd.read_csv(PILOT_SUMMARY_CSV)

    assert list(summary_df.columns) == SUMMARY_COLUMNS
    assert len(summary_df) == len(grid_df) * len(EXPECTED_YEARS) == 12
    assert not summary_df.duplicated(subset=["lake_id", "year"]).any()
    assert set(summary_df["lake_id"]) == set(grid_df["lake_id"])
    assert set(summary_df["year"].astype(int)) == set(EXPECTED_YEARS)
    assert (summary_df["crs"] == "EPSG:32644").all()
    assert (summary_df["valid_pixel_fraction"] >= 0.70).all()
    assert summary_df["status"].isin(["ok", "skipped_existing"]).all()

    ob_le_2023 = summary_df.loc[summary_df["year"] <= 2023, "has_open_buildings"]
    ob_gt_2023 = summary_df.loc[summary_df["year"] > 2023, "has_open_buildings"]
    assert ob_le_2023.astype(bool).all()
    assert (~ob_gt_2023.astype(bool)).all()

    for _, row in summary_df.iterrows():
        tif = Path(str(row["tif_path"]))
        assert tif.exists(), f"Summary references missing GeoTIFF: {tif}"


def test_pilot_geotiffs_alignment_bands_and_values() -> None:
    grid_df = pd.read_csv(PILOT_GRID_CSV)
    assert len(grid_df) == 3

    for _, lake in grid_df.iterrows():
        lake_id = str(lake["lake_id"])
        expected_w = int(lake["width_px"])
        expected_h = int(lake["height_px"])
        expected_transform = make_locked_transform(
            float(lake["bbox_minx"]),
            float(lake["bbox_maxy"]),
            float(lake["scale_m"]),
        )

        transforms_seen: list[Affine] = []
        shapes_seen: list[tuple[int, int]] = []

        for year in EXPECTED_YEARS:
            tif_path = PILOT_RAW_DIR / lake_id / f"{year}.tif"
            assert tif_path.exists(), f"Missing pilot GeoTIFF: {tif_path}"

            with rasterio.open(tif_path) as ds:
                assert ds.crs is not None and ds.crs.to_string() == "EPSG:32644"
                assert ds.count == 9
                assert list(ds.descriptions) == EXPECTED_BANDS
                assert all(dt_name == "float32" for dt_name in ds.dtypes)
                assert ds.nodata is not None and math.isnan(float(ds.nodata))
                assert ds.width == expected_w
                assert ds.height == expected_h
                assert ds.transform.almost_equals(expected_transform, precision=1e-6)

                transforms_seen.append(ds.transform)
                shapes_seen.append((ds.height, ds.width))

                data = ds.read()

            assert data.shape == (9, expected_h, expected_w)
            assert data.dtype == np.float32

            # Sentinel-2 bands (0..6): reflectance 0..1 with >= 70% finite pixel coverage
            s2 = data[:7]
            valid_px = np.all(np.isfinite(s2), axis=0)
            valid_frac = float(valid_px.mean())
            assert valid_frac >= 0.70, f"{lake_id}/{year} valid_frac={valid_frac:.4f} < 0.70"

            s2_valid_vals = s2[:, valid_px]
            assert float(np.median(s2_valid_vals)) > 0.0
            assert float(np.median(s2_valid_vals)) < 1.0
            assert float(np.min(s2_valid_vals)) > -0.5
            assert float(np.max(s2_valid_vals)) < 2.5

            # Dynamic World label band (7): integer class codes 0..8 where finite
            dw = data[7]
            dw_finite = dw[np.isfinite(dw)]
            assert dw_finite.size > 0, f"{lake_id}/{year} has no finite dw_label pixels"
            assert np.all((dw_finite >= 0.0) & (dw_finite <= 8.0))
            assert np.all(dw_finite == np.floor(dw_finite))

            # Open Buildings presence band (8): valid [0, 1] for <= 2023, all-NaN for 2025
            ob = data[8]
            if year <= 2023:
                ob_finite = ob[np.isfinite(ob)]
                assert ob_finite.size > 0, f"{lake_id}/{year} has no finite ob_presence pixels"
                assert float(np.min(ob_finite)) >= 0.0
                assert float(np.max(ob_finite)) <= 1.0
            else:
                assert np.all(np.isnan(ob)), f"{lake_id}/{year} ob_presence must be all-NaN"

        # Strict cross-year pixel-for-pixel lock check
        assert len(set(shapes_seen)) == 1
        assert all(t == transforms_seen[0] for t in transforms_seen)
