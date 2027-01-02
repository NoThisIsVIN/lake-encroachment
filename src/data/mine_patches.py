"""Stage 3: Aligned 64x64 patch slicer and 4-class candidate auto-miner.

Usage:
    uv run python -m src.data.mine_patches \
        --raw-dir data/raw/pilot \
        --boundaries-dir data/manifests/pilot_boundaries \
        --out-dir data/patches/pilot \
        [--stride 64] [--max-per-lake 60]

With summer composites from ``export_imagery --season pre_monsoon``, add seasonal pairs
(post-monsoon water -> same-year dry bed -> refilled by the next export):
    uv run python -m src.data.mine_patches --season pre_monsoon \
        --raw-dir data/raw/full --pre-monsoon-dir data/raw/full_pre_monsoon \
        --boundaries-dir data/manifests/full_boundaries --out-dir data/patches/full --stride 48
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import rasterize, sieve
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform as warp_transform

from src.data.config import DEFAULT_CONFIG_PATH, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_BAND_NAMES = [
    "B2",
    "B3",
    "B4",
    "B8",
    "B8A",
    "B11",
    "B12",
    "dw_label",
    "ob_presence",
]

CANDIDATE_COLUMNS = [
    "pair_id",
    "lake_id",
    "lake_name",
    "region",
    "split",
    "t1_year",
    "t2_year",
    "t3_year",
    "row_px",
    "col_px",
    "center_lat",
    "center_lon",
    "lake_overlap_frac",
    "auto_class",
    "auto_score",
    "ndwi_loss_frac",
    "ndvi_gain_frac",
    "ob_gain_frac",
    "dw_built_gain_frac",
    "dw_veg_gain_frac",
    "dw_bare_t2_water_t3_frac",
    "array_path",
    "preview_path",
    "google_earth_url",
]

VALID_AUTO_CLASSES = ("construction", "weeds", "seasonal", "no_change")
_CLASS_PRIORITY = {"construction": 0, "weeds": 1, "seasonal": 2, "no_change": 3}

# Dynamic World class IDs
_DW_WATER = 0
_DW_VEG_CLASSES = (2, 3, 4, 5)  # grass, flooded_vegetation, crops, shrub_and_scrub
_DW_BUILT = 6
_DW_BARE = 7

_B11 = 5  # SWIR1 position in the 7-band Sentinel-2 stack

_NDWI_WATER = 0.05
# Dynamic World smears its water label 1-2 px over embankments (NDWI there is about -0.4), so
# outside core_lake a DW water pixel also needs this much spectral support.
_NDWI_DW_SUPPORT = -0.15
_NDBI_DRY = -0.10
_SWIR_DRY = 0.12  # B11: flooded scrub is about 0.08, dry lakebed 0.18-0.39 (medians)
_MIN_CONSTRUCTION_PX = 4
# A seasonal tag needs a clearly visible dry area: 0.4 ha and 5 % of the lakebed in the patch.
_MIN_SEASONAL_PX = 40
_MIN_SEASONAL_CORE_FRAC = 0.05
# Two seasonal windows of the same year pair sharing this much area are near-identical patches.
_MAX_SEASONAL_OVERLAP = 0.50


def compute_spectral_indices(s2_bands: np.ndarray) -> np.ndarray:
    """Compute [NDWI, NDVI, NDBI] float32 array from (7, H, W) Sentinel-2 reflectance.

    Band order: [B2, B3, B4, B8, B8A, B11, B12].
    """
    if s2_bands.ndim != 3 or s2_bands.shape[0] != 7:
        raise ValueError(f"Expected s2_bands shape (7, H, W), got {s2_bands.shape}.")

    b3 = s2_bands[1].astype(np.float64, copy=False)
    b4 = s2_bands[2].astype(np.float64, copy=False)
    b8 = s2_bands[3].astype(np.float64, copy=False)
    b11 = s2_bands[5].astype(np.float64, copy=False)

    eps = 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (b3 - b8) / (b3 + b8 + eps)
        ndvi = (b8 - b4) / (b8 + b4 + eps)
        ndbi = (b11 - b8) / (b11 + b8 + eps)

    stacked = np.stack([ndwi, ndvi, ndbi], axis=0)
    clipped = np.where(np.isfinite(stacked), np.clip(stacked, -1.0, 1.0), np.nan)
    return clipped.astype(np.float32)


def compute_slice_starts(length: int, patch_size: int, stride: int) -> list[int]:
    """Generate patch start indices covering [0, length - patch_size] without duplicates."""
    if length < patch_size:
        raise ValueError(
            f"Raster dimension ({length} px) is smaller than patch_size ({patch_size} px)."
        )
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}.")

    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def rasterize_lake_mask(
    core_geom: Any,
    buffered_geom: Any,
    height: int,
    width: int,
    transform: Affine,
) -> np.ndarray:
    """Rasterize core_lake=1, buffered_roi outside core=2, outside buffer=0 (uint8)."""
    buf_mask = rasterize(
        [(buffered_geom, 1)],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    core_mask = rasterize(
        [(core_geom, 1)],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=False,
    )
    lake_mask = np.zeros((height, width), dtype=np.uint8)
    lake_mask[buf_mask > 0] = 2
    lake_mask[core_mask > 0] = 1
    return lake_mask


def load_and_verify_lake_rasters(
    lake_dir: Path,
    years: list[int],
    expected_crs: str,
    expected_grid: dict[str, Any] | None = None,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, Any]]:
    """Load available year GeoTIFFs for a lake and enforce pixel-for-pixel alignment.

    Raises ValueError immediately on any CRS, shape, band-count, band-name, or affine
    transform mismatch across years or against the locked grid specification.
    """
    available_paths: list[tuple[int, Path]] = []
    for yr in sorted(years):
        tif_path = lake_dir / f"{yr}.tif"
        if tif_path.exists():
            available_paths.append((yr, tif_path))

    if not available_paths:
        return {}, {}

    ref_shape: tuple[int, int] | None = None
    ref_transform: Affine | None = None
    ref_crs: str | None = None

    expected_transform: Affine | None = None
    expected_shape: tuple[int, int] | None = None
    if expected_grid is not None:
        expected_shape = (int(expected_grid["height_px"]), int(expected_grid["width_px"]))
        scale_m = float(expected_grid["scale_m"])
        expected_transform = from_origin(
            float(expected_grid["bbox_minx"]),
            float(expected_grid["bbox_maxy"]),
            scale_m,
            scale_m,
        )

    year_data: dict[int, dict[str, np.ndarray]] = {}
    for yr, tif_path in available_paths:
        with rasterio.open(tif_path) as src:
            crs_str = src.crs.to_string() if src.crs is not None else ""
            shape = (src.height, src.width)
            transform = src.transform

            if crs_str != expected_crs:
                raise ValueError(
                    f"CRS mismatch in {tif_path}: expected {expected_crs}, got {crs_str!r}."
                )
            if src.count != 9:
                raise ValueError(
                    f"Band count mismatch in {tif_path}: expected 9 bands, got {src.count}."
                )

            descs = [d for d in src.descriptions if d]
            if descs and list(src.descriptions) != EXPECTED_BAND_NAMES:
                raise ValueError(
                    f"Band description mismatch in {tif_path}: "
                    f"expected {EXPECTED_BAND_NAMES}, got {list(src.descriptions)}."
                )

            if expected_shape is not None and shape != expected_shape:
                raise ValueError(
                    f"Shape mismatch vs locked grid in {tif_path}: "
                    f"expected {expected_shape}, got {shape}."
                )
            if expected_transform is not None and not transform.almost_equals(
                expected_transform, precision=1e-5
            ):
                raise ValueError(
                    f"Transform mismatch vs locked grid in {tif_path}: "
                    f"expected {expected_transform}, got {transform}."
                )

            if ref_shape is None:
                ref_shape = shape
                ref_transform = transform
                ref_crs = crs_str
            else:
                if shape != ref_shape:
                    raise ValueError(
                        f"Cross-year shape mismatch in {tif_path}: "
                        f"expected {ref_shape}, got {shape}."
                    )
                if crs_str != ref_crs:
                    raise ValueError(
                        f"Cross-year CRS mismatch in {tif_path}: "
                        f"expected {ref_crs}, got {crs_str}."
                    )
                assert ref_transform is not None
                if not transform.almost_equals(ref_transform, precision=1e-5):
                    raise ValueError(
                        f"Cross-year affine transform mismatch in {tif_path}: "
                        f"expected {ref_transform}, got {transform}."
                    )

            arr = src.read().astype(np.float32, copy=False)

        s2 = arr[:7]
        dw = arr[7]
        ob = arr[8]
        indices = compute_spectral_indices(s2)
        year_data[yr] = {
            "s2": s2,
            "indices": indices,
            "dw": dw,
            "ob": ob,
        }

    assert ref_shape is not None and ref_transform is not None and ref_crs is not None
    meta = {
        "height": ref_shape[0],
        "width": ref_shape[1],
        "transform": ref_transform,
        "crs": ref_crs,
    }
    return year_data, meta


def open_water_mask(indices: np.ndarray, dw: np.ndarray, lake_mask: np.ndarray) -> np.ndarray:
    """Open water inside ``core_lake`` or its buffer.

    In the buffer a Dynamic World water label alone is not enough, which keeps label bleed over
    shoreline houses from being treated as "former water".
    """
    ndwi = indices[0]
    finite = np.isfinite(ndwi)
    dw_water = np.isfinite(dw) & (np.rint(dw) == _DW_WATER)
    supported = finite & (ndwi > _NDWI_DW_SUPPORT)
    spectral = finite & (ndwi > _NDWI_WATER)
    return (lake_mask > 0) & (spectral | (dw_water & (supported | (lake_mask == 1))))


def dry_bed_mask(indices: np.ndarray, swir: np.ndarray | None = None) -> np.ndarray:
    """Bare dry ground by spectrum: low NDWI, low NDVI, and bright in SWIR (NDBI).

    The SWIR test rejects turbid shallow water, which looks tan and has a low NDWI but still
    absorbs SWIR. ``swir`` (B11 reflectance) also rejects flooded scrub, which passes the ratio
    tests but is dark. Dynamic World is not used because it labels cracked dry lakebed as built,
    crops or shrub.
    """
    ndwi, ndvi, ndbi = indices[0], indices[1], indices[2]
    finite = np.isfinite(ndwi) & np.isfinite(ndvi) & np.isfinite(ndbi)
    with np.errstate(invalid="ignore"):
        dry = finite & (ndwi < -0.05) & (ndvi < 0.25) & (ndbi > _NDBI_DRY)
        return dry if swir is None else dry & (swir > _SWIR_DRY)


def _clear_water(indices: np.ndarray) -> np.ndarray:
    """Water that is not weed-covered: some NDWI support and low NDVI."""
    with np.errstate(invalid="ignore"):
        return (indices[0] > _NDWI_DW_SUPPORT) & (indices[1] < 0.25)


def _drop_specks(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Keep only 8-connected clusters of at least ``min_px`` pixels."""
    if not mask.any():
        return mask
    return sieve(mask.astype(np.uint8), size=min_px, connectivity=8).astype(bool) & mask


def _grow3x3(mask: np.ndarray, pad_value: bool) -> np.ndarray:
    """3x3 binary dilation of ``mask`` with a fixed value assumed beyond the patch edge."""
    p = np.pad(mask, 1, constant_values=pad_value)
    out = np.zeros_like(mask)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out


def entering_clusters(mask: np.ndarray, zone: np.ndarray, min_px: int) -> np.ndarray:
    """Clusters of ``mask`` inside ``zone`` that reach past the zone's outermost pixel ring.

    The outer ring mixes lake and bank at 10 m, so a cluster confined to it is usually the roof or
    road next to the lake, not something built in it.
    """
    interior = ~_grow3x3(~zone, pad_value=False)
    inside = _drop_specks(mask & zone, min_px)
    kept = inside & interior
    while True:
        grown = _grow3x3(kept, pad_value=False) & inside
        if np.array_equal(grown, kept):
            return kept
        kept = grown


def classify_patch_triplet(
    t1_indices: np.ndarray,
    t2_indices: np.ndarray,
    t3_indices: np.ndarray,
    t1_dw: np.ndarray,
    t2_dw: np.ndarray,
    t3_dw: np.ndarray,
    t1_ob: np.ndarray,
    t2_ob: np.ndarray,
    t3_ob: np.ndarray,
    lake_mask: np.ndarray,
    t1_year: int,
    t2_year: int,
    t3_year: int,
    ob_max_year: int = 2023,
    later_water: np.ndarray | None = None,
    t1_swir: np.ndarray | None = None,
    t2_swir: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute lake change metrics and assign auto_class + auto_score (0..1).

    Enforces rubric priority: construction > weeds > seasonal > no_change,
    respects Open Buildings temporal cutoff (<= ob_max_year), and requires
    multi-pixel footprints (>= 4 connected px for construction) to reject noise.

    Construction only counts change that enters ``core_lake`` or ``t1`` open water, never
    remodelling in the 100 m urban buffer. Seasonal works in both directions, inside
    ``core_lake`` only: water -> dry bed that refills in ``t3`` or a later exported year
    (``later_water``), and dry bed -> water.
    """
    ndwi_t1, ndvi_t1, _ = t1_indices[0], t1_indices[1], t1_indices[2]
    ndwi_t2, ndvi_t2, ndbi_t2 = t2_indices[0], t2_indices[1], t2_indices[2]
    ndwi_t3, ndvi_t3, ndbi_t3 = t3_indices[0], t3_indices[1], t3_indices[2]

    roi_mask = lake_mask > 0
    core_mask = lake_mask == 1
    n_roi = int(roi_mask.sum())

    # Water masks in t1, t2, t3 inside lake + shoreline buffer
    water_t1 = open_water_mask(t1_indices, t1_dw, lake_mask)
    n_water_t1 = int(water_t1.sum())
    water_t2 = open_water_mask(t2_indices, t2_dw, lake_mask)
    water_t3 = open_water_mask(t3_indices, t3_dw, lake_mask)
    shore_zone = core_mask | water_t1

    # 1. NDWI water loss fraction
    ndwi_loss_mask = (
        water_t1
        & np.isfinite(ndwi_t1)
        & np.isfinite(ndwi_t2)
        & ((ndwi_t2 - ndwi_t1) < -0.15)
    )
    ndwi_loss_frac = float(ndwi_loss_mask.sum() / n_water_t1) if n_water_t1 > 0 else 0.0

    # 2. Open Buildings gain fraction (valid strictly for <= ob_max_year)
    ob_t1_valid = (t1_year <= ob_max_year) and bool(np.any(np.isfinite(t1_ob[roi_mask])))
    ob_t2_valid = (t2_year <= ob_max_year) and bool(np.any(np.isfinite(t2_ob[roi_mask])))
    ob_t3_valid = (t3_year <= ob_max_year) and bool(np.any(np.isfinite(t3_ob[roi_mask])))

    if ob_t2_valid:
        ob2_high = roi_mask & np.isfinite(t2_ob) & (t2_ob > 0.35)
        if ob_t1_valid:
            ob1_low = np.isfinite(t1_ob) & (t1_ob < 0.25)
            ob_gain_roi = ob2_high & ob1_low
            # Inside t1 water, ignore pixels that were already strongly built in t1
            ob_gain_water = ob2_high & water_t1 & (~np.isfinite(t1_ob) | (t1_ob < 0.35))
        else:
            ob_gain_roi = np.zeros_like(roi_mask)
            ob_gain_water = ob2_high & water_t1
        ob_gain_mask = ob_gain_roi | ob_gain_water
    else:
        ob2_high = np.zeros_like(roi_mask)
        ob_gain_mask = np.zeros_like(roi_mask)

    ob_gain_frac = float(ob_gain_mask.sum() / n_roi) if n_roi > 0 else 0.0

    # Persistence of OB gain into t3 (stays non-water or retains OB/built signal)
    if ob_t3_valid:
        ob3_persists = (np.isfinite(t3_ob) & (t3_ob > 0.25)) | (~water_t3)
    else:
        ob3_persists = ~water_t3
    ob_gain_persist_mask = ob_gain_mask & ob3_persists
    ob_gain_persist_px = int(ob_gain_persist_mask.sum())
    ob_gain_persist_core_or_water_px = int(
        entering_clusters(ob_gain_persist_mask, shore_zone, _MIN_CONSTRUCTION_PX).sum()
    )
    ob_gain_persist_frac = float(ob_gain_persist_px / n_roi) if n_roi > 0 else 0.0

    # 3. Dynamic World built gain (t1 water -> t2 built, persisting or high NDBI in t3)
    dw2_built = np.isfinite(t2_dw) & (np.rint(t2_dw) == _DW_BUILT)
    dw3_built = np.isfinite(t3_dw) & (np.rint(t3_dw) == _DW_BUILT)
    dw3_bare = np.isfinite(t3_dw) & (np.rint(t3_dw) == _DW_BARE)
    ndbi3_high = np.isfinite(ndbi_t3) & (ndbi_t3 > -0.05) & (~water_t3)
    t3_built_persist = dw3_built | dw3_bare | ndbi3_high

    dw_built_gain_mask = entering_clusters(
        water_t1 & dw2_built & t3_built_persist, shore_zone, _MIN_CONSTRUCTION_PX
    )
    dw_built_gain_px = int(dw_built_gain_mask.sum())
    dw_built_gain_frac = float(dw_built_gain_px / n_water_t1) if n_water_t1 > 0 else 0.0

    # Secondary construction cue for recent periods (e.g., filled in t2 -> built in t3,
    # or persistent high-NDBI non-vegetated fill across t2 & t3 when OB is unavailable)
    fill_to_built_mask = entering_clusters(
        water_t1 & (~water_t2) & np.isfinite(ndwi_t2) & (ndwi_t2 < -0.05) & dw3_built,
        shore_zone,
        _MIN_CONSTRUCTION_PX,
    )
    fill_to_built_px = int(fill_to_built_mask.sum())
    fill_to_built_frac = float(fill_to_built_px / n_water_t1) if n_water_t1 > 0 else 0.0

    persistent_ndbi_mask = (
        water_t1
        & (~water_t2)
        & (~water_t3)
        & np.isfinite(ndwi_t2)
        & (ndwi_t2 < -0.15)
        & np.isfinite(ndbi_t2)
        & (ndbi_t2 > 0.05)
        & np.isfinite(ndvi_t2)
        & (ndvi_t2 < 0.20)
        & np.isfinite(ndwi_t3)
        & (ndwi_t3 < -0.15)
        & np.isfinite(ndbi_t3)
        & (ndbi_t3 > 0.05)
        & np.isfinite(ndvi_t3)
        & (ndvi_t3 < 0.20)
    )
    persistent_ndbi_px = int(persistent_ndbi_mask.sum())
    persistent_ndbi_frac = (
        float(persistent_ndbi_px / n_water_t1) if n_water_t1 > 0 else 0.0
    )

    # 4. Vegetation / weeds gain (near-zero building presence in t2)
    if ob_t2_valid:
        no_building_t2 = (~dw2_built) & (~(np.isfinite(t2_ob) & (t2_ob >= 0.15)))
    else:
        no_building_t2 = ~dw2_built

    dw2_veg = np.isfinite(t2_dw) & np.isin(np.rint(t2_dw), _DW_VEG_CLASSES)
    dw1_veg = np.isfinite(t1_dw) & np.isin(np.rint(t1_dw), _DW_VEG_CLASSES)
    dw_veg_gain_mask = water_t1 & (~dw1_veg) & dw2_veg & no_building_t2
    dw_veg_gain_px = int(dw_veg_gain_mask.sum())
    dw_veg_gain_frac = float(dw_veg_gain_px / n_water_t1) if n_water_t1 > 0 else 0.0

    ndvi_gain_mask = (
        water_t1
        & np.isfinite(ndvi_t2)
        & (ndvi_t2 > 0.30)
        & (~np.isfinite(ndvi_t1) | ((ndvi_t2 - ndvi_t1) > 0.12))
        & no_building_t2
    )
    ndvi_gain_px = int(ndvi_gain_mask.sum())
    ndvi_gain_frac = float(ndvi_gain_px / n_water_t1) if n_water_t1 > 0 else 0.0

    # 5. Seasonal drying or refill of the lakebed itself. Water coming back is what proves the
    # dry state was temporary, so ground that stays dry is never tagged seasonal.
    refills_later = water_t3 if later_water is None else (water_t3 | later_water)
    dry_t1, dry_t2 = dry_bed_mask(t1_indices, t1_swir), dry_bed_mask(t2_indices, t2_swir)
    clear_t1 = water_t1 & _clear_water(t1_indices)
    clear_t2 = water_t2 & _clear_water(t2_indices)
    drying_px = int((core_mask & clear_t1 & dry_t2 & (~ob2_high) & refills_later).sum())
    refill_px = int((core_mask & dry_t1 & (~water_t1) & clear_t2).sum())
    # A dry bed that mostly turns green is weed growth, not a refill.
    with np.errstate(invalid="ignore"):
        regrowth_px = int((core_mask & dry_t1 & (ndvi_t2 > 0.30)).sum())
    if regrowth_px > refill_px:
        refill_px = 0
    n_core = int(core_mask.sum())
    seasonal_px = max(drying_px, refill_px)
    # Share of the lakebed in this patch that switched between bare bed and water, in whichever
    # direction is larger (the CSV column name predates the dry-bed -> water direction).
    dw_bare_t2_water_t3_frac = float(seasonal_px / n_core) if n_core > 0 else 0.0

    # 6. Priority class assignment: construction > weeds > seasonal > no_change
    # Require OB construction gain to actually enter core_lake or t1 water (>= 4 px)
    # so routine building remodeling outside the lake in the 100 m urban buffer does
    # not hijack weeds/seasonal/no_change patches.
    n_core_or_water = int(shore_zone.sum())
    ob_gain_core_frac = (
        float(ob_gain_persist_core_or_water_px / n_core_or_water)
        if n_core_or_water > 0
        else 0.0
    )
    const_by_ob = ob_t2_valid and (ob_gain_persist_core_or_water_px >= _MIN_CONSTRUCTION_PX)
    const_by_dw = (dw_built_gain_px >= _MIN_CONSTRUCTION_PX) and (dw_built_gain_frac >= 0.01)
    const_by_fill_built = (fill_to_built_px >= _MIN_CONSTRUCTION_PX) and (fill_to_built_frac >= 0.015)
    const_by_post_ob_ndbi = (
        (not ob_t2_valid)
        and (persistent_ndbi_px >= 8)
        and (persistent_ndbi_frac >= 0.03)
    )

    is_construction = (
        const_by_ob or const_by_dw or const_by_fill_built or const_by_post_ob_ndbi
    )
    is_weeds = (
        (dw_veg_gain_px >= 8 and dw_veg_gain_frac >= 0.05)
        or (ndvi_gain_px >= 8 and ndvi_gain_frac >= 0.05)
    )
    is_seasonal = (
        seasonal_px >= _MIN_SEASONAL_PX and dw_bare_t2_water_t3_frac >= _MIN_SEASONAL_CORE_FRAC
    )
    # When t1 is mostly dry, a few weedy pixels are already 5 % of the little water left. Weeds
    # outrank a clear seasonal change only if they cover the same minimum visible area.
    if is_seasonal and max(dw_veg_gain_px, ndvi_gain_px) < _MIN_SEASONAL_PX:
        is_weeds = False

    if is_construction:
        auto_class = "construction"
        strength = max(
            min(1.0, max(ob_gain_core_frac, ob_gain_persist_frac) / 0.10)
            if const_by_ob
            else 0.0,
            min(1.0, dw_built_gain_frac / 0.15) if const_by_dw else 0.0,
            min(1.0, fill_to_built_frac / 0.15) if const_by_fill_built else 0.0,
            min(1.0, persistent_ndbi_frac / 0.20) if const_by_post_ob_ndbi else 0.0,
        )
        auto_score = float(np.clip(0.60 + 0.40 * strength, 0.60, 1.0))
    elif is_weeds:
        auto_class = "weeds"
        strength = min(1.0, max(dw_veg_gain_frac, ndvi_gain_frac) / 0.35)
        auto_score = float(np.clip(0.40 + 0.45 * strength, 0.40, 0.85))
    elif is_seasonal:
        auto_class = "seasonal"
        strength = min(1.0, dw_bare_t2_water_t3_frac / 0.35)
        auto_score = float(np.clip(0.30 + 0.45 * strength, 0.30, 0.75))
    else:
        auto_class = "no_change"
        auto_score = float(np.clip(0.05 + 0.20 * min(1.0, ndwi_loss_frac / 0.25), 0.0, 0.25))

    highlight_mask = roi_mask & (ob2_high | dw_built_gain_mask | fill_to_built_mask)

    return {
        "auto_class": auto_class,
        "auto_score": round(auto_score, 4),
        "ndwi_loss_frac": round(ndwi_loss_frac, 4),
        "ndvi_gain_frac": round(ndvi_gain_frac, 4),
        "ob_gain_frac": round(ob_gain_frac, 4),
        "dw_built_gain_frac": round(dw_built_gain_frac, 4),
        "dw_veg_gain_frac": round(dw_veg_gain_frac, 4),
        "dw_bare_t2_water_t3_frac": round(dw_bare_t2_water_t3_frac, 4),
        "highlight_mask": highlight_mask,
    }


def _compute_rgb_bounds(
    s2_list: list[np.ndarray],
) -> tuple[float, float]:
    """Compute a shared 2%-98% reflectance stretch clamped to sensible Sentinel-2 bounds."""
    samples: list[np.ndarray] = []
    for s2 in s2_list:
        rgb = s2[[2, 1, 0], :, :]
        finite = rgb[np.isfinite(rgb)]
        if finite.size > 0:
            samples.append(finite)

    if not samples:
        return 0.02, 0.30

    all_vals = np.concatenate(samples)
    if all_vals.size < 32:
        return 0.02, 0.30

    p2, p98 = np.percentile(all_vals, [2, 98])
    lo = float(np.clip(p2, 0.0, 0.06))
    hi = float(np.clip(p98, 0.22, 0.35))
    if hi <= lo + 0.05:
        lo, hi = 0.02, 0.30
    return lo, hi


def _s2_to_rgb_uint8(s2: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Convert (7, H, W) S2 reflectance to (H, W, 3) uint8 RGB image."""
    rgb = np.transpose(s2[[2, 1, 0], :, :], (1, 2, 0)).astype(np.float32, copy=False)
    valid = np.all(np.isfinite(rgb), axis=-1)
    scaled = (rgb - lo) / max(hi - lo, 1e-6)
    scaled = np.clip(np.where(np.isfinite(scaled), scaled, 0.0), 0.0, 1.0)
    out = (scaled * 255.0).round().astype(np.uint8)
    out[~valid] = (30, 30, 30)
    return out


def _ndwi_diff_to_rgb_uint8(ndwi_t1: np.ndarray, ndwi_t2: np.ndarray) -> np.ndarray:
    """Render NDWI diff (t2 - t1) as red=loss, white=0, blue=gain (H, W, 3) uint8."""
    diff = ndwi_t2 - ndwi_t1
    valid = np.isfinite(diff)
    v = np.clip(np.where(valid, diff / 0.50, 0.0), -1.0, 1.0)

    rgb = np.full((*diff.shape, 3), 255.0, dtype=np.float32)

    neg = v < 0.0
    if np.any(neg):
        t = -v[neg]  # 0..1
        rgb[neg, 0] = 255.0 - 40.0 * t
        rgb[neg, 1] = 255.0 * (1.0 - t) + 25.0 * t
        rgb[neg, 2] = 255.0 * (1.0 - t) + 28.0 * t

    pos = v > 0.0
    if np.any(pos):
        t = v[pos]  # 0..1
        rgb[pos, 0] = 255.0 * (1.0 - t) + 33.0 * t
        rgb[pos, 1] = 255.0 * (1.0 - t) + 102.0 * t
        rgb[pos, 2] = 255.0 * (1.0 - t) + 172.0 * t

    out = np.clip(rgb, 0.0, 255.0).round().astype(np.uint8)
    out[~valid] = (128, 128, 128)
    return out


def _upscale_nearest(arr: np.ndarray, scale: int) -> np.ndarray:
    """Fast integer nearest-neighbor upscale preserving sharp 10 m pixels."""
    return np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)


def _overlay_core_outline(
    panel_rgb: np.ndarray,
    core_mask_small: np.ndarray,
    scale: int,
    color: tuple[int, int, int] = (0, 240, 255),
) -> np.ndarray:
    """Draw a crisp 1-2 px boundary outline of core_lake onto an upscaled panel."""
    out = panel_rgb.copy()
    core_up = _upscale_nearest(core_mask_small.astype(bool), scale)
    edge = core_up & (
        ~np.pad(core_up[:-1, :], ((1, 0), (0, 0)), constant_values=True)
        | ~np.pad(core_up[1:, :], ((0, 1), (0, 0)), constant_values=True)
        | ~np.pad(core_up[:, :-1], ((0, 0), (1, 0)), constant_values=True)
        | ~np.pad(core_up[:, 1:], ((0, 0), (0, 1)), constant_values=True)
    )
    # Dilate edge by 1 px outward/inward for readability at 256x256
    edge2 = (
        edge
        | np.pad(edge[:-1, :], ((1, 0), (0, 0)), constant_values=False)
        | np.pad(edge[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    )
    out[edge2] = color
    return out


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load Pillow default scalable font (Pillow >= 10.3) with safe fallback."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_preview_png(
    out_path: Path,
    t1_s2: np.ndarray,
    t2_s2: np.ndarray,
    t3_s2: np.ndarray,
    t1_indices: np.ndarray,
    t2_indices: np.ndarray,
    lake_mask: np.ndarray,
    highlight_mask: np.ndarray,
    meta: dict[str, Any],
) -> None:
    """Render a crisp 4-panel preview PNG using Pillow + numpy only."""
    scale = 4
    patch_h, patch_w = lake_mask.shape
    panel_h, panel_w = patch_h * scale, patch_w * scale
    pad = 12
    header_h = 34
    label_h = 22
    footer_h = 28

    lo, hi = _compute_rgb_bounds([t1_s2, t2_s2, t3_s2])
    core_mask = lake_mask == 1
    t2_label = str(meta.get("_t2_label") or meta["t2_year"])

    p1 = _upscale_nearest(_s2_to_rgb_uint8(t1_s2, lo, hi), scale)
    p1 = _overlay_core_outline(p1, core_mask, scale, color=(0, 240, 255))

    p2 = _upscale_nearest(_s2_to_rgb_uint8(t2_s2, lo, hi), scale)
    p2 = _overlay_core_outline(p2, core_mask, scale, color=(0, 210, 235))

    p3 = _upscale_nearest(_ndwi_diff_to_rgb_uint8(t1_indices[0], t2_indices[0]), scale)
    p3 = _overlay_core_outline(p3, core_mask, scale, color=(0, 150, 175))

    p4_small = _s2_to_rgb_uint8(t3_s2, lo, hi).astype(np.float32)
    if np.any(highlight_mask):
        red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
        in_core_hi = highlight_mask & core_mask
        in_buf_hi = highlight_mask & (~core_mask)
        if np.any(in_buf_hi):
            p4_small[in_buf_hi] = 0.72 * p4_small[in_buf_hi] + 0.28 * red
        if np.any(in_core_hi):
            p4_small[in_core_hi] = 0.52 * p4_small[in_core_hi] + 0.48 * red
    p4 = _upscale_nearest(np.clip(p4_small, 0, 255).round().astype(np.uint8), scale)
    p4 = _overlay_core_outline(p4, core_mask, scale, color=(0, 210, 235))

    total_w = 4 * panel_w + 5 * pad
    total_h = header_h + label_h + panel_h + footer_h + pad

    canvas = Image.new("RGB", (total_w, total_h), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    font_header = _load_font(15)
    font_label = _load_font(12)
    font_footer = _load_font(12)

    # Header bar
    draw.rectangle([(0, 0), (total_w, header_h)], fill=(15, 23, 42))
    header_text = (
        f"{meta['lake_name']} ({meta['split']})  |  "
        f"{meta['t1_year']} -> {t2_label} (check {meta['t3_year']})  |  "
        f"auto: {str(meta['auto_class']).upper()} ({meta['auto_score']:.2f})  |  "
        f"core: {meta['lake_overlap_frac'] * 100:.0f}%"
    )
    draw.text((pad, 8), header_text, fill=(248, 250, 252), font=font_header)

    panels = [
        (p1, f"t1: {meta['t1_year']} RGB (cyan=core)"),
        (p2, f"t2: {t2_label} RGB"),
        (p3, f"NDWI Diff ({t2_label}-{meta['t1_year']}): Red- / Blue+"),
        (p4, f"t3: {meta['t3_year']} RGB (red=OB/Built)"),
    ]

    y_label = header_h + 4
    y_panel = header_h + label_h
    for idx, (arr, title) in enumerate(panels):
        x0 = pad + idx * (panel_w + pad)
        draw.text((x0, y_label), title, fill=(226, 232, 240), font=font_label)
        canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, y_panel))
        draw.rectangle(
            [(x0 - 1, y_panel - 1), (x0 + panel_w, y_panel + panel_h)],
            outline=(71, 85, 105),
            width=1,
        )

    footer_text = (
        f"NDWI loss: {meta['ndwi_loss_frac']:.2f}  |  "
        f"OB gain: {meta['ob_gain_frac']:.3f}  |  "
        f"DW built: {meta['dw_built_gain_frac']:.3f}  |  "
        f"DW veg: {meta['dw_veg_gain_frac']:.2f}  |  "
        f"NDVI gain: {meta['ndvi_gain_frac']:.2f}  |  "
        f"Bare->Water: {meta['dw_bare_t2_water_t3_frac']:.2f}  |  "
        f"({meta['center_lat']:.5f}, {meta['center_lon']:.5f})"
    )
    draw.text((pad, y_panel + panel_h + 8), footer_text, fill=(203, 213, 225), font=font_footer)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def _format_output_path(path: Path, base_dir: Path = REPO_ROOT) -> str:
    """Format path as forward-slash relative path from repo root when inside it."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _drop_near_duplicate_seasonal(
    records: list[dict[str, Any]], patch_size: int
) -> list[dict[str, Any]]:
    """Drop seasonal windows that mostly repeat a stronger seasonal window of the same year pair.

    The slicer appends one extra window at the far edge, which can sit a few pixels from its
    neighbour. Other classes keep those windows so existing pair_ids stay stable.
    """
    kept: list[dict[str, Any]] = []
    dropped: set[str] = set()
    seasonal = [r for r in records if r["auto_class"] == "seasonal"]
    for rec in sorted(seasonal, key=lambda r: (-r["auto_score"], r["pair_id"])):
        for other in kept:
            if (rec["t1_year"], rec["_t2_label"]) != (other["t1_year"], other["_t2_label"]):
                continue
            dy = max(0, patch_size - abs(rec["row_px"] - other["row_px"]))
            dx = max(0, patch_size - abs(rec["col_px"] - other["col_px"]))
            if dy * dx >= _MAX_SEASONAL_OVERLAP * patch_size**2:
                dropped.add(rec["pair_id"])
                break
        else:
            kept.append(rec)
    return [r for r in records if r["pair_id"] not in dropped]


def _select_capped_candidates(
    records: list[dict[str, Any]],
    max_per_lake: int,
) -> list[dict[str, Any]]:
    """Select up to max_per_lake candidates for a lake while preserving class diversity."""
    if len(records) <= max_per_lake:
        return records

    by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in VALID_AUTO_CLASSES}
    for rec in records:
        by_class[rec["auto_class"]].append(rec)

    for cls in VALID_AUTO_CLASSES:
        by_class[cls].sort(key=lambda r: (-r["auto_score"], r["pair_id"]))

    # Stratified target shares giving priority to encroachment & confuser classes
    quotas = {
        "construction": max(1, int(round(max_per_lake * 0.40))),
        "weeds": max(1, int(round(max_per_lake * 0.25))),
        "seasonal": max(1, int(round(max_per_lake * 0.20))),
        "no_change": max(1, max_per_lake - int(round(max_per_lake * 0.85))),
    }

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for cls in VALID_AUTO_CLASSES:
        take = by_class[cls][: quotas[cls]]
        for rec in take:
            if len(selected) < max_per_lake:
                selected.append(rec)
                used_ids.add(rec["pair_id"])

    if len(selected) < max_per_lake:
        leftovers = [r for r in records if r["pair_id"] not in used_ids]
        leftovers.sort(
            key=lambda r: (_CLASS_PRIORITY[r["auto_class"]], -r["auto_score"], r["pair_id"])
        )
        selected.extend(leftovers[: max_per_lake - len(selected)])

    return selected


def mine_patches(
    raw_dir: Path,
    boundaries_dir: Path,
    out_dir: Path,
    stride: int | None = None,
    max_per_lake: int | None = None,
    min_lake_overlap: float = 0.05,
    years: list[int] | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    pre_monsoon_dir: Path | None = None,
) -> pd.DataFrame:
    """Slice aligned 64x64 patch pairs, auto-mine 4 classes, and write arrays/previews/CSV.

    ``pre_monsoon_dir`` adds seasonal-only pairs from summer composites: ``t1`` is the post-monsoon
    image, ``t2`` the pre-monsoon image of the same year (so ``t1_year == t2_year`` and the
    ``pair_id`` reads ``<lake>_<year>_<year>pre_<t3>_...``), ``t3`` the next post-monsoon export.
    """
    cfg = load_config(config_path)
    expected_crs = str(cfg["imagery"]["crs"])
    patch_size = int(cfg["patches"]["size_px"])
    stride_px = int(cfg["patches"]["stride_px"]) if stride is None else int(stride)
    ob_max_year = int(cfg["imagery"]["open_buildings_max_year"])
    target_years = sorted(
        int(y) for y in (years if years is not None else cfg["imagery"]["default_years"])
    )

    if len(target_years) < 3:
        raise ValueError(f"Need at least 3 years to form triplets, got {target_years}.")

    triplets = [
        (target_years[i], target_years[i + 1], target_years[i + 2])
        for i in range(len(target_years) - 2)
    ]

    grid_csv = boundaries_dir / "lakes_locked_grid.csv"
    gpkg_path = boundaries_dir / "lakes_boundaries.gpkg"
    if not grid_csv.exists():
        raise FileNotFoundError(f"Missing locked grid CSV: {grid_csv}")
    if not gpkg_path.exists():
        raise FileNotFoundError(f"Missing boundaries GeoPackage: {gpkg_path}")

    grid_df = pd.read_csv(grid_csv)
    if grid_df.empty:
        raise ValueError(f"Locked grid CSV is empty: {grid_csv}")

    # Guardrail 3: verify zero train/test lake_id leakage before mining
    train_ids = set(grid_df.loc[grid_df["split"] == "train", "lake_id"])
    test_ids = set(grid_df.loc[grid_df["split"] == "test", "lake_id"])
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"Train/test lake_id overlap detected in locked grid: {sorted(overlap)}")

    core_gdf = gpd.read_file(gpkg_path, layer="core_lake")
    buf_gdf = gpd.read_file(gpkg_path, layer="buffered_roi")
    if core_gdf.crs is None or core_gdf.crs.to_string() != expected_crs:
        core_gdf = core_gdf.to_crs(expected_crs)
    if buf_gdf.crs is None or buf_gdf.crs.to_string() != expected_crs:
        buf_gdf = buf_gdf.to_crs(expected_crs)

    core_by_id = dict(zip(core_gdf["lake_id"], core_gdf.geometry))
    buf_by_id = dict(zip(buf_gdf["lake_id"], buf_gdf.geometry))

    arrays_dir = out_dir / "arrays"
    previews_dir = out_dir / "previews"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    written_arrays: set[Path] = set()
    written_previews: set[Path] = set()

    for _, grid_row in grid_df.iterrows():
        lake_id = str(grid_row["lake_id"])
        lake_name = str(grid_row["name"])
        region = str(grid_row["region"])
        split = str(grid_row["split"])
        lake_dir = raw_dir / lake_id

        if not lake_dir.exists():
            print(f"[WARN] Missing raw imagery directory for {lake_id}: {lake_dir}; skipping.")
            continue

        year_data, meta = load_and_verify_lake_rasters(
            lake_dir=lake_dir,
            years=target_years,
            expected_crs=expected_crs,
            expected_grid=grid_row.to_dict(),
        )
        if not year_data:
            print(f"[WARN] No GeoTIFFs found for {lake_id} in {lake_dir}; skipping.")
            continue

        if lake_id not in core_by_id or lake_id not in buf_by_id:
            raise ValueError(f"Lake {lake_id} missing from {gpkg_path} core_lake/buffered_roi.")

        height = int(meta["height"])
        width = int(meta["width"])
        transform: Affine = meta["transform"]

        lake_mask_full = rasterize_lake_mask(
            core_geom=core_by_id[lake_id],
            buffered_geom=buf_by_id[lake_id],
            height=height,
            width=width,
            transform=transform,
        )

        row_starts = compute_slice_starts(height, patch_size, stride_px)
        col_starts = compute_slice_starts(width, patch_size, stride_px)

        lake_candidates: list[dict[str, Any]] = []
        # (t1_year, t2_year, t3_year, t2 stack, t2 label, pair_id tag, seasonal pairs only)
        pairs: list[tuple[int, int, int, dict[str, np.ndarray], str, str, bool]] = []

        for t1_yr, t2_yr, t3_yr in triplets:
            if not (t1_yr in year_data and t2_yr in year_data and t3_yr in year_data):
                print(
                    f"[WARN] Skipping triplet ({t1_yr}, {t2_yr}, {t3_yr}) for {lake_id}: "
                    "one or more years missing."
                )
                continue

            tag = f"{t1_yr}_{t2_yr}_{t3_yr}"
            pairs.append((t1_yr, t2_yr, t3_yr, year_data[t2_yr], str(t2_yr), tag, False))

        if pre_monsoon_dir is not None:
            pre_data, _ = load_and_verify_lake_rasters(
                lake_dir=pre_monsoon_dir / lake_id,
                years=target_years,
                expected_crs=expected_crs,
                expected_grid=grid_row.to_dict(),
            )
            if not pre_data:
                print(f"[WARN] No pre-monsoon GeoTIFFs for {lake_id} in {pre_monsoon_dir}.")
            for yr, stack in pre_data.items():
                following = [y for y in year_data if y > yr]
                # Without a later post-monsoon image there is no proof that the bed refilled.
                if yr in year_data and following:
                    t3_yr = min(following)
                    tag = f"{yr}_{yr}pre_{t3_yr}"
                    pairs.append((yr, yr, t3_yr, stack, f"{yr} pre-monsoon", tag, True))

        for t1_yr, t2_yr, t3_yr, d2, t2_label, pair_tag, seasonal_only in pairs:
            d1 = year_data[t1_yr]
            d3 = year_data[t3_yr]
            later_years = [y for y in year_data if y > t3_yr]
            later_water_full = np.zeros((height, width), dtype=bool)
            for y in later_years:
                later_water_full |= open_water_mask(
                    year_data[y]["indices"], year_data[y]["dw"], lake_mask_full
                )

            for r0 in row_starts:
                r1 = r0 + patch_size
                for c0 in col_starts:
                    c1 = c0 + patch_size
                    patch_mask = lake_mask_full[r0:r1, c0:c1]
                    lake_overlap_frac = float(np.mean(patch_mask == 1))
                    if lake_overlap_frac < min_lake_overlap:
                        continue

                    t1_idx = d1["indices"][:, r0:r1, c0:c1]
                    t2_idx = d2["indices"][:, r0:r1, c0:c1]
                    t3_idx = d3["indices"][:, r0:r1, c0:c1]
                    t1_dw = d1["dw"][r0:r1, c0:c1]
                    t2_dw = d2["dw"][r0:r1, c0:c1]
                    t3_dw = d3["dw"][r0:r1, c0:c1]
                    t1_ob = d1["ob"][r0:r1, c0:c1]
                    t2_ob = d2["ob"][r0:r1, c0:c1]
                    t3_ob = d3["ob"][r0:r1, c0:c1]

                    result = classify_patch_triplet(
                        t1_indices=t1_idx,
                        t2_indices=t2_idx,
                        t3_indices=t3_idx,
                        t1_dw=t1_dw,
                        t2_dw=t2_dw,
                        t3_dw=t3_dw,
                        t1_ob=t1_ob,
                        t2_ob=t2_ob,
                        t3_ob=t3_ob,
                        lake_mask=patch_mask,
                        t1_year=t1_yr,
                        t2_year=t2_yr,
                        t3_year=t3_yr,
                        ob_max_year=ob_max_year,
                        later_water=later_water_full[r0:r1, c0:c1],
                        t1_swir=d1["s2"][_B11, r0:r1, c0:c1],
                        t2_swir=d2["s2"][_B11, r0:r1, c0:c1],
                    )
                    if seasonal_only and result["auto_class"] != "seasonal":
                        continue

                    center_x, center_y = transform @ (
                        c0 + patch_size / 2.0,
                        r0 + patch_size / 2.0,
                    )
                    lons, lats = warp_transform(
                        expected_crs, "EPSG:4326", [center_x], [center_y]
                    )
                    center_lon = float(lons[0])
                    center_lat = float(lats[0])

                    pair_id = f"{lake_id}_{pair_tag}_r{r0:04d}_c{c0:04d}"
                    array_file = arrays_dir / f"{pair_id}.npz"
                    preview_file = previews_dir / f"{pair_id}.png"
                    google_earth_url = (
                        f"https://earth.google.com/web/@{center_lat:.6f},{center_lon:.6f},"
                        "400a,1200d,35y,0h,0t,0r"
                    )

                    lake_candidates.append(
                        {
                            "pair_id": pair_id,
                            "lake_id": lake_id,
                            "lake_name": lake_name,
                            "region": region,
                            "split": split,
                            "t1_year": t1_yr,
                            "t2_year": t2_yr,
                            "t3_year": t3_yr,
                            "row_px": r0,
                            "col_px": c0,
                            "center_lat": round(center_lat, 6),
                            "center_lon": round(center_lon, 6),
                            "lake_overlap_frac": round(lake_overlap_frac, 4),
                            "auto_class": result["auto_class"],
                            "auto_score": result["auto_score"],
                            "ndwi_loss_frac": result["ndwi_loss_frac"],
                            "ndvi_gain_frac": result["ndvi_gain_frac"],
                            "ob_gain_frac": result["ob_gain_frac"],
                            "dw_built_gain_frac": result["dw_built_gain_frac"],
                            "dw_veg_gain_frac": result["dw_veg_gain_frac"],
                            "dw_bare_t2_water_t3_frac": result["dw_bare_t2_water_t3_frac"],
                            "array_path": _format_output_path(array_file),
                            "preview_path": _format_output_path(preview_file),
                            "google_earth_url": google_earth_url,
                            # Internal payload for writing selected files
                            "_t2_stack": d2,
                            "_t2_label": t2_label,
                            "_array_file": array_file,
                            "_preview_file": preview_file,
                            "_r0": r0,
                            "_r1": r1,
                            "_c0": c0,
                            "_c1": c1,
                            "_patch_mask": patch_mask,
                            "_highlight_mask": result["highlight_mask"],
                        }
                    )

        lake_candidates = _drop_near_duplicate_seasonal(lake_candidates, patch_size)
        if max_per_lake is not None and max_per_lake > 0:
            lake_candidates = _select_capped_candidates(lake_candidates, max_per_lake)

        # Write .npz arrays and 4-panel preview PNGs for selected candidates
        for rec in lake_candidates:
            r0, r1, c0, c1 = rec["_r0"], rec["_r1"], rec["_c0"], rec["_c1"]
            d1 = year_data[rec["t1_year"]]
            d2 = rec["_t2_stack"]
            d3 = year_data[rec["t3_year"]]

            t1_s2 = d1["s2"][:, r0:r1, c0:c1].astype(np.float32, copy=False)
            t2_s2 = d2["s2"][:, r0:r1, c0:c1].astype(np.float32, copy=False)
            t3_s2 = d3["s2"][:, r0:r1, c0:c1].astype(np.float32, copy=False)
            t1_idx = d1["indices"][:, r0:r1, c0:c1].astype(np.float32, copy=False)
            t2_idx = d2["indices"][:, r0:r1, c0:c1].astype(np.float32, copy=False)
            t1_dw = d1["dw"][r0:r1, c0:c1].astype(np.float32, copy=False)
            t2_dw = d2["dw"][r0:r1, c0:c1].astype(np.float32, copy=False)
            t1_ob = d1["ob"][r0:r1, c0:c1].astype(np.float32, copy=False)
            t2_ob = d2["ob"][r0:r1, c0:c1].astype(np.float32, copy=False)
            patch_mask = rec["_patch_mask"].astype(np.uint8, copy=False)

            np.savez_compressed(
                rec["_array_file"],
                t1_s2=t1_s2,
                t2_s2=t2_s2,
                t1_indices=t1_idx,
                t2_indices=t2_idx,
                t1_dw=t1_dw,
                t2_dw=t2_dw,
                t1_ob=t1_ob,
                t2_ob=t2_ob,
                lake_mask=patch_mask,
            )

            render_preview_png(
                out_path=rec["_preview_file"],
                t1_s2=t1_s2,
                t2_s2=t2_s2,
                t3_s2=t3_s2,
                t1_indices=t1_idx,
                t2_indices=t2_idx,
                lake_mask=patch_mask,
                highlight_mask=rec["_highlight_mask"],
                meta=rec,
            )

            written_arrays.add(rec["_array_file"].resolve())
            written_previews.add(rec["_preview_file"].resolve())
            all_rows.append({col: rec[col] for col in CANDIDATE_COLUMNS})

        print(f"Mined {len(lake_candidates)} candidate patches for {lake_id} ({split}).")

    # Remove stale artifacts from any prior run with different stride/cap in the same out_dir
    for stale_npz in arrays_dir.glob("*.npz"):
        if stale_npz.resolve() not in written_arrays:
            stale_npz.unlink()
    for stale_png in previews_dir.glob("*.png"):
        if stale_png.resolve() not in written_previews:
            stale_png.unlink()

    candidates_df = pd.DataFrame(all_rows, columns=CANDIDATE_COLUMNS)
    if not candidates_df.empty:
        candidates_df = candidates_df.sort_values(
            by=["auto_score", "lake_id", "t1_year", "row_px", "col_px"],
            ascending=[False, True, True, True, True],
        ).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "candidates.csv"
    candidates_df.to_csv(csv_path, index=False)

    print("\n=== Stage 3 Candidate Mining Summary ===")
    print(f"Total candidates: {len(candidates_df)}")
    if not candidates_df.empty:
        print("By auto_class:")
        print(candidates_df["auto_class"].value_counts().to_string())
        print("\nBy lake_id x auto_class:")
        print(
            pd.crosstab(candidates_df["lake_id"], candidates_df["auto_class"]).to_string()
        )
    print(f"\nSaved candidates CSV: {csv_path}")
    return candidates_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Slice aligned 64x64 patch pairs and auto-mine 4-class candidates."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        required=True,
        help="Directory containing <lake_id>/<year>.tif aligned GeoTIFFs.",
    )
    parser.add_argument(
        "--boundaries-dir",
        type=Path,
        required=True,
        help="Directory containing lakes_boundaries.gpkg and lakes_locked_grid.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for arrays/, previews/, and candidates.csv.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Patch slicing stride in pixels (defaults to config patches.stride_px).",
    )
    parser.add_argument(
        "--max-per-lake",
        type=int,
        default=None,
        help="Optional maximum number of candidate patches retained per lake.",
    )
    parser.add_argument(
        "--min-lake-overlap",
        type=float,
        default=0.05,
        help="Minimum fraction of patch pixels inside core_lake (default: 0.05).",
    )
    parser.add_argument(
        "--season",
        choices=("post_monsoon", "pre_monsoon"),
        default="post_monsoon",
        help="pre_monsoon also mines seasonal pairs from summer composites (default: post_monsoon).",
    )
    parser.add_argument(
        "--pre-monsoon-dir",
        type=Path,
        default=None,
        help="Summer GeoTIFFs for --season pre_monsoon (default: <raw-dir>_pre_monsoon).",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=None,
        help="Years to mine triplets from (defaults to config imagery.default_years).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to project_config.yaml.",
    )
    args = parser.parse_args(argv)
    pre_monsoon_dir: Path | None = None
    if args.season == "pre_monsoon":
        pre_monsoon_dir = args.pre_monsoon_dir or args.raw_dir.with_name(
            f"{args.raw_dir.name}_pre_monsoon"
        )
        if not pre_monsoon_dir.is_dir():
            parser.error(
                f"{pre_monsoon_dir} not found; export it first with "
                "`python -m src.data.export_imagery --season pre_monsoon`."
            )
    elif args.pre_monsoon_dir is not None:
        parser.error("--pre-monsoon-dir requires --season pre_monsoon")
    mine_patches(
        raw_dir=args.raw_dir,
        boundaries_dir=args.boundaries_dir,
        out_dir=args.out_dir,
        stride=args.stride,
        max_per_lake=args.max_per_lake,
        min_lake_overlap=args.min_lake_overlap,
        years=args.years,
        config_path=args.config,
        pre_monsoon_dir=pre_monsoon_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
