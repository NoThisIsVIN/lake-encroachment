"""Unit and integration tests for Stage 3 patch slicing and 4-class candidate auto-mining."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from shapely.geometry import box

from src.data.mine_patches import (
    CANDIDATE_COLUMNS,
    EXPECTED_BAND_NAMES,
    VALID_AUTO_CLASSES,
    classify_patch_triplet,
    compute_slice_starts,
    compute_spectral_indices,
    load_and_verify_lake_rasters,
    mine_patches,
)

PILOT_CANDIDATES_CSV = Path("data/patches/pilot/candidates.csv")
EXPECTED_NPZ_KEYS = {
    "t1_s2": ((7, 64, 64), np.float32),
    "t2_s2": ((7, 64, 64), np.float32),
    "t1_indices": ((3, 64, 64), np.float32),
    "t2_indices": ((3, 64, 64), np.float32),
    "t1_dw": ((64, 64), np.float32),
    "t2_dw": ((64, 64), np.float32),
    "t1_ob": ((64, 64), np.float32),
    "t2_ob": ((64, 64), np.float32),
    "lake_mask": ((64, 64), np.uint8),
}


def _make_water_stack(h: int = 64, w: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic open-water Sentinel-2 (7, H, W), dw_label (H, W), ob (H, W)."""
    s2 = np.zeros((7, h, w), dtype=np.float32)
    s2[0] = 0.06  # B2 Blue
    s2[1] = 0.09  # B3 Green
    s2[2] = 0.05  # B4 Red
    s2[3] = 0.03  # B8 NIR -> NDWI = (0.09-0.03)/(0.12) = +0.50, NDVI = -0.25
    s2[4] = 0.03  # B8A
    s2[5] = 0.02  # B11 SWIR1 -> NDBI = -0.20
    s2[6] = 0.02  # B12
    dw = np.zeros((h, w), dtype=np.float32)  # 0 = water
    ob = np.full((h, w), 0.01, dtype=np.float32)
    return s2, dw, ob


def _write_synthetic_tif(
    path: Path,
    s2: np.ndarray,
    dw: np.ndarray,
    ob: np.ndarray,
    crs: str = "EPSG:32644",
    minx: float = 405900.0,
    maxy: float = 1450320.0,
    scale_m: float = 10.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = dw.shape
    data = np.concatenate([s2, dw[None, :, :], ob[None, :, :]], axis=0).astype(np.float32)
    transform = from_origin(minx, maxy, scale_m, scale_m)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=9,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(data)
        for idx, name in enumerate(EXPECTED_BAND_NAMES, start=1):
            dst.set_band_description(idx, name)


def test_compute_slice_starts_covers_edges_without_duplicates() -> None:
    assert compute_slice_starts(64, 64, 64) == [0]
    assert compute_slice_starts(128, 64, 64) == [0, 64]
    assert compute_slice_starts(132, 64, 64) == [0, 64, 68]
    assert compute_slice_starts(110, 64, 64) == [0, 46]
    assert compute_slice_starts(206, 64, 32) == [0, 32, 64, 96, 128, 142]
    with pytest.raises(ValueError, match="smaller than patch_size"):
        compute_slice_starts(60, 64, 64)


def test_auto_mining_four_classes_and_priority() -> None:
    lake_mask = np.ones((64, 64), dtype=np.uint8)  # full core_lake

    # 1. no_change (including pre-existing buildings outside water that do not expand)
    s1, dw1, ob1 = _make_water_stack()
    s2, dw2, ob2 = _make_water_stack()
    s3, dw3, ob3 = _make_water_stack()
    # Add pre-existing shoreline building block across t1, t2, t3 (should remain no_change)
    for s, dw, ob in ((s1, dw1, ob1), (s2, dw2, ob2), (s3, dw3, ob3)):
        s[:, 0:10, 0:10] = np.array([0.15, 0.16, 0.18, 0.15, 0.15, 0.25, 0.22])[:, None, None]
        dw[0:10, 0:10] = 6.0
        ob[0:10, 0:10] = 0.85
    res_nc = classify_patch_triplet(
        compute_spectral_indices(s1),
        compute_spectral_indices(s2),
        compute_spectral_indices(s3),
        dw1,
        dw2,
        dw3,
        ob1,
        ob2,
        ob3,
        lake_mask,
        2019,
        2021,
        2023,
    )
    assert res_nc["auto_class"] == "no_change"
    assert res_nc["ob_gain_frac"] == 0.0
    assert res_nc["dw_built_gain_frac"] == 0.0
    assert 0.0 <= res_nc["auto_score"] <= 1.0

    # 2. seasonal (water in t1 -> dry bare mud in t2 -> returns to water in t3)
    s1, dw1, ob1 = _make_water_stack()
    s2, dw2, ob2 = _make_water_stack()
    s3, dw3, ob3 = _make_water_stack()
    # 20x20 dry lakebed in t2: low NDWI, low NDVI, DW bare (7)
    s2[1, 10:30, 10:30] = 0.12  # B3
    s2[2, 10:30, 10:30] = 0.16  # B4
    s2[3, 10:30, 10:30] = 0.19  # B8 -> NDWI=-0.225, NDVI=+0.085
    dw2[10:30, 10:30] = 7.0
    res_seas = classify_patch_triplet(
        compute_spectral_indices(s1),
        compute_spectral_indices(s2),
        compute_spectral_indices(s3),
        dw1,
        dw2,
        dw3,
        ob1,
        ob2,
        ob3,
        lake_mask,
        2019,
        2021,
        2023,
    )
    assert res_seas["auto_class"] == "seasonal"
    assert res_seas["dw_bare_t2_water_t3_frac"] > 0.05
    assert 0.0 < res_seas["auto_score"] <= 1.0

    # 3. weeds (water in t1 -> floating/emergent vegetation in t2 with no buildings)
    s1, dw1, ob1 = _make_water_stack()
    s2, dw2, ob2 = _make_water_stack()
    s3, dw3, ob3 = _make_water_stack()
    s2[1, 15:40, 15:40] = 0.08  # B3
    s2[2, 15:40, 15:40] = 0.06  # B4
    s2[3, 15:40, 15:40] = 0.35  # B8 -> NDVI = +0.71, NDWI = -0.63
    dw2[15:40, 15:40] = 3.0  # flooded_vegetation
    res_weeds = classify_patch_triplet(
        compute_spectral_indices(s1),
        compute_spectral_indices(s2),
        compute_spectral_indices(s3),
        dw1,
        dw2,
        dw3,
        ob1,
        ob2,
        ob3,
        lake_mask,
        2019,
        2021,
        2023,
    )
    assert res_weeds["auto_class"] == "weeds"
    assert res_weeds["dw_veg_gain_frac"] > 0.10
    assert res_weeds["ndvi_gain_frac"] > 0.10

    # 4. construction (water in t1 -> built + OB gain in t2, persisting in t3)
    # Also add weeds in another corner to verify construction > weeds priority!
    s2[1, 0:12, 0:12] = 0.16
    s2[2, 0:12, 0:12] = 0.19
    s2[3, 0:12, 0:12] = 0.21
    s2[5, 0:12, 0:12] = 0.30  # high NDBI
    dw2[0:12, 0:12] = 6.0
    ob2[0:12, 0:12] = 0.72
    s3[:, 0:12, 0:12] = s2[:, 0:12, 0:12]
    dw3[0:12, 0:12] = 6.0
    ob3[0:12, 0:12] = 0.78
    res_const = classify_patch_triplet(
        compute_spectral_indices(s1),
        compute_spectral_indices(s2),
        compute_spectral_indices(s3),
        dw1,
        dw2,
        dw3,
        ob1,
        ob2,
        ob3,
        lake_mask,
        2019,
        2021,
        2023,
    )
    assert res_const["auto_class"] == "construction"
    assert res_const["ob_gain_frac"] > 0.02
    assert res_const["dw_built_gain_frac"] > 0.02
    assert res_const["auto_score"] > res_weeds["auto_score"]

    # 5. 2025 cutoff safety: NaN ob_presence in t3 (2025) must still classify cleanly with finite metrics
    ob3_nan = np.full((64, 64), np.nan, dtype=np.float32)
    res_2025 = classify_patch_triplet(
        compute_spectral_indices(s1),
        compute_spectral_indices(s2),
        compute_spectral_indices(s3),
        dw1,
        dw2,
        dw3,
        ob1,
        ob2,
        ob3_nan,
        lake_mask,
        2021,
        2023,
        2025,
    )
    assert res_2025["auto_class"] == "construction"
    for k in (
        "auto_score",
        "ndwi_loss_frac",
        "ndvi_gain_frac",
        "ob_gain_frac",
        "dw_built_gain_frac",
        "dw_veg_gain_frac",
        "dw_bare_t2_water_t3_frac",
    ):
        assert np.isfinite(res_2025[k])

    # 6. Post-2023 cutoff when t2 > 2023 (OB NaN in t2 and t3): DW built still detects construction,
    #    while ob_gain_frac stays cleanly 0.0 (not NaN).
    ob2_nan = np.full((64, 64), np.nan, dtype=np.float32)
    res_post_ob = classify_patch_triplet(
        compute_spectral_indices(s1),
        compute_spectral_indices(s2),
        compute_spectral_indices(s3),
        dw1,
        dw2,
        dw3,
        ob1,
        ob2_nan,
        ob3_nan,
        lake_mask,
        2023,
        2025,
        2026,
    )
    assert res_post_ob["auto_class"] == "construction"
    assert res_post_ob["ob_gain_frac"] == 0.0
    assert res_post_ob["dw_built_gain_frac"] > 0.02

    # 7. Rubric rule #4: ignore isolated 1-2 bright pixels (boats/glare)
    s1n, dw1n, ob1n = _make_water_stack()
    s2n, dw2n, ob2n = _make_water_stack()
    s3n, dw3n, ob3n = _make_water_stack()
    dw2n[20, 20:22] = 6.0  # only 2 pixels
    ob2n[20, 20:22] = 0.80
    dw3n[20, 20:22] = 6.0
    ob3n[20, 20:22] = 0.80
    res_noise = classify_patch_triplet(
        compute_spectral_indices(s1n),
        compute_spectral_indices(s2n),
        compute_spectral_indices(s3n),
        dw1n,
        dw2n,
        dw3n,
        ob1n,
        ob2n,
        ob3n,
        lake_mask,
        2019,
        2021,
        2023,
    )
    assert res_noise["auto_class"] == "no_change"


def test_alignment_mismatch_raises(tmp_path: Path) -> None:
    s_base, dw_base, ob_base = _make_water_stack(64, 64)

    # Shape mismatch across years
    lake_shape = tmp_path / "lake_shape"
    _write_synthetic_tif(lake_shape / "2019.tif", s_base, dw_base, ob_base)
    s_big, dw_big, ob_big = _make_water_stack(68, 64)
    _write_synthetic_tif(lake_shape / "2021.tif", s_big, dw_big, ob_big)
    with pytest.raises(ValueError, match="shape mismatch"):
        load_and_verify_lake_rasters(lake_shape, [2019, 2021, 2023], "EPSG:32644")

    # Transform mismatch across years
    lake_tx = tmp_path / "lake_tx"
    _write_synthetic_tif(lake_tx / "2019.tif", s_base, dw_base, ob_base, minx=405900.0)
    _write_synthetic_tif(lake_tx / "2021.tif", s_base, dw_base, ob_base, minx=405910.0)
    with pytest.raises(ValueError, match="transform mismatch"):
        load_and_verify_lake_rasters(lake_tx, [2019, 2021, 2023], "EPSG:32644")

    # CRS mismatch
    lake_crs = tmp_path / "lake_crs"
    _write_synthetic_tif(lake_crs / "2019.tif", s_base, dw_base, ob_base, crs="EPSG:32643")
    with pytest.raises(ValueError, match="CRS mismatch"):
        load_and_verify_lake_rasters(lake_crs, [2019, 2021, 2023], "EPSG:32644")


def test_end_to_end_synthetic_mine_patches(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    bdir = tmp_path / "boundaries"
    out_dir = tmp_path / "patches"
    bdir.mkdir(parents=True)

    minx, maxy = 405900.0, 1450320.0
    width, height = 80, 70
    maxx = minx + width * 10.0
    miny = maxy - height * 10.0

    grid_df = pd.DataFrame(
        [
            {
                "lake_id": "synth_test_lake",
                "name": "Synthetic Test Lake",
                "region": "chennai",
                "split": "train",
                "osm_area_ha": 25.0,
                "jrc_area_ha": 25.0,
                "core_area_ha": 25.0,
                "buffered_area_ha": 45.0,
                "bbox_minx": minx,
                "bbox_miny": miny,
                "bbox_maxx": maxx,
                "bbox_maxy": maxy,
                "width_px": width,
                "height_px": height,
                "approx_patches_64": 1,
                "crs": "EPSG:32644",
                "scale_m": 10,
            }
        ]
    )
    grid_df.to_csv(bdir / "lakes_locked_grid.csv", index=False)

    core_geom = box(minx + 100, miny + 100, maxx - 100, maxy - 100)
    buf_geom = box(minx + 20, miny + 20, maxx - 20, maxy - 20)
    gpkg = bdir / "lakes_boundaries.gpkg"
    gpd.GeoDataFrame(
        [{"lake_id": "synth_test_lake", "geometry": core_geom}], crs="EPSG:32644"
    ).to_file(gpkg, layer="core_lake", driver="GPKG")
    gpd.GeoDataFrame(
        [{"lake_id": "synth_test_lake", "geometry": buf_geom}], crs="EPSG:32644"
    ).to_file(gpkg, layer="buffered_roi", driver="GPKG")

    s1, dw1, ob1 = _make_water_stack(height, width)
    s2, dw2, ob2 = _make_water_stack(height, width)
    s3, dw3, ob3 = _make_water_stack(height, width)
    # Inject weeds in 2021
    s2[3, 15:45, 15:45] = 0.40
    dw2[15:45, 15:45] = 3.0
    _write_synthetic_tif(raw_dir / "synth_test_lake" / "2019.tif", s1, dw1, ob1, minx=minx, maxy=maxy)
    _write_synthetic_tif(raw_dir / "synth_test_lake" / "2021.tif", s2, dw2, ob2, minx=minx, maxy=maxy)
    _write_synthetic_tif(raw_dir / "synth_test_lake" / "2023.tif", s3, dw3, ob3, minx=minx, maxy=maxy)

    df = mine_patches(
        raw_dir=raw_dir,
        boundaries_dir=bdir,
        out_dir=out_dir,
        stride=64,
        years=[2019, 2021, 2023],
    )
    assert list(df.columns) == CANDIDATE_COLUMNS
    assert len(df) == 4  # rows [0, 6] x cols [0, 16]
    assert (df["auto_class"] == "weeds").all()
    for _, row in df.iterrows():
        npz_path = Path(row["array_path"])
        png_path = Path(row["preview_path"])
        assert npz_path.exists()
        assert png_path.exists()
        with np.load(npz_path) as z:
            assert set(z.files) == set(EXPECTED_NPZ_KEYS.keys())
            for key, (shape, dtype) in EXPECTED_NPZ_KEYS.items():
                assert z[key].shape == shape
                assert z[key].dtype == dtype
        with Image.open(png_path) as img:
            assert img.width > 500 and img.height > 200
        assert str(row["google_earth_url"]).startswith("https://earth.google.com/web/@")
        assert 12.0 < float(row["center_lat"]) < 14.0
        assert 79.0 < float(row["center_lon"]) < 81.0

    # Verify --max-per-lake caps output cleanly
    capped_dir = tmp_path / "patches_capped"
    df_capped = mine_patches(
        raw_dir=raw_dir,
        boundaries_dir=bdir,
        out_dir=capped_dir,
        stride=64,
        max_per_lake=2,
        years=[2019, 2021, 2023],
    )
    assert len(df_capped) == 2
    assert len(list((capped_dir / "arrays").glob("*.npz"))) == 2
    assert len(list((capped_dir / "previews").glob("*.png"))) == 2


def test_pilot_candidates_integration() -> None:
    if not PILOT_CANDIDATES_CSV.exists():
        pytest.skip("Pilot candidates.csv not generated yet (waiting on Stage 2 pilot export).")

    df = pd.read_csv(PILOT_CANDIDATES_CSV)
    assert list(df.columns) == CANDIDATE_COLUMNS
    assert len(df) > 0, "Pilot candidates.csv must not be empty."
    assert df["pair_id"].is_unique

    # Guardrail 3: zero train/test lake_id overlap
    train_ids = set(df.loc[df["split"] == "train", "lake_id"])
    test_ids = set(df.loc[df["split"] == "test", "lake_id"])
    assert train_ids.isdisjoint(test_ids), f"Train/test leakage: {train_ids & test_ids}"
    assert len(train_ids) >= 1 and len(test_ids) >= 1

    assert set(df["auto_class"].unique()).issubset(set(VALID_AUTO_CLASSES))
    assert ((df["auto_score"] >= 0.0) & (df["auto_score"] <= 1.0)).all()
    assert (df["lake_overlap_frac"] >= 0.05).all()

    for _, row in df.iterrows():
        arr_rel = str(row["array_path"])
        prev_rel = str(row["preview_path"])
        assert "\\" not in arr_rel and "\\" not in prev_rel
        assert not Path(arr_rel).is_absolute()
        assert not Path(prev_rel).is_absolute()

        arr_path = Path(arr_rel)
        prev_path = Path(prev_rel)
        assert arr_path.exists(), f"Missing array file: {arr_path}"
        assert prev_path.exists(), f"Missing preview file: {prev_path}"

        with np.load(arr_path) as z:
            assert set(z.files) == set(EXPECTED_NPZ_KEYS.keys())
            for key, (exp_shape, exp_dtype) in EXPECTED_NPZ_KEYS.items():
                assert z[key].shape == exp_shape, f"{arr_path} {key} shape mismatch"
                assert z[key].dtype == exp_dtype, f"{arr_path} {key} dtype mismatch"
            assert set(np.unique(z["lake_mask"])).issubset({0, 1, 2})

        with Image.open(prev_path) as img:
            img.verify()

        url = str(row["google_earth_url"])
        assert url.startswith("https://earth.google.com/web/@")
        assert ",400a,1200d,35y,0h,0t,0r" in url
        assert 10.0 <= float(row["center_lat"]) <= 20.0
        assert 77.0 <= float(row["center_lon"]) <= 84.0
