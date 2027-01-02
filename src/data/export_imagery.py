"""Stage 2: Export pixel-locked multi-year Sentinel-2, Dynamic World, and Open Buildings GeoTIFFs.

Usage:
    uv run python -m src.data.export_imagery \
        --boundaries-dir data/manifests/pilot_boundaries \
        --out-dir data/raw/pilot \
        --years 2019 2021 2023 2025

Summer low-water composites (Apr 15 - Jun 15) for extra ``seasonal`` pairs, on the same locked
grids. Use a separate output directory:
    uv run python -m src.data.export_imagery --season pre_monsoon \
        --boundaries-dir data/manifests/full_boundaries \
        --out-dir data/raw/full_pre_monsoon
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine, from_origin
from shapely.geometry.base import BaseGeometry

from src.data.config import DEFAULT_CONFIG_PATH, load_config
from src.gee_auth import initialize_ee

T = TypeVar("T")

AUX_BANDS = ("dw_label", "ob_presence")
DEFAULT_SEASON = "post_monsoon"
WIDEN_STEPS_DAYS = (0, 15, 30)
DEFAULT_TILE_SIZE_PX = 512
_NODATA_SENTINEL = -9999.0
_NODATA_CUTOFF = -9998.0

SUMMARY_COLUMNS = [
    "lake_id",
    "split",
    "year",
    "tif_path",
    "width_px",
    "height_px",
    "crs",
    "window_start",
    "window_end",
    "window_widened_days",
    "s2_scene_count",
    "valid_pixel_fraction",
    "has_open_buildings",
    "status",
]


@dataclass(frozen=True)
class TileSpec:
    """Pixel slice and locked UTM origin for a single computePixels request."""

    row_start: int
    col_start: int
    height: int
    width: int
    translate_x: float
    translate_y: float


def expected_band_names(cfg: dict[str, Any]) -> list[str]:
    """Return the exact 9-band output order from project config."""
    return list(cfg["imagery"]["sentinel2_bands"]) + list(AUX_BANDS)


def config_for_season(cfg: dict[str, Any], season: str) -> dict[str, Any]:
    """Return a copy of ``cfg`` whose composite window is that of ``season``."""
    seasons = cfg["imagery"]["seasons"]
    if season not in seasons:
        raise ValueError(f"Unknown season {season!r}; expected one of {sorted(seasons)}.")
    out = copy.deepcopy(cfg)
    out["imagery"]["composite_start_mmdd"] = str(seasons[season]["start_mmdd"])
    out["imagery"]["composite_end_mmdd"] = str(seasons[season]["end_mmdd"])
    return out


def compute_date_window(
    year: int,
    start_mmdd: str,
    end_mmdd: str,
    widen_days: int = 0,
) -> tuple[dt.date, dt.date]:
    """Compute inclusive (start_date, end_date) widened symmetrically by widen_days."""
    start_m, start_d = (int(part) for part in start_mmdd.split("-"))
    end_m, end_d = (int(part) for part in end_mmdd.split("-"))
    base_start = dt.date(year, start_m, start_d)
    base_end = dt.date(year, end_m, end_d)
    delta = dt.timedelta(days=int(widen_days))
    return (base_start - delta, base_end + delta)


def make_locked_transform(bbox_minx: float, bbox_maxy: float, scale_m: float) -> Affine:
    """Create the locked north-up UTM affine transform for a lake grid."""
    return from_origin(float(bbox_minx), float(bbox_maxy), float(scale_m), float(scale_m))


def compute_tile_specs(
    bbox_minx: float,
    bbox_maxy: float,
    width_px: int,
    height_px: int,
    scale_m: float,
    tile_size_px: int = DEFAULT_TILE_SIZE_PX,
) -> list[TileSpec]:
    """Partition a lake grid into tiles <= tile_size_px so computePixels stays under 48 MB."""
    if width_px <= 0 or height_px <= 0:
        raise ValueError(f"Invalid grid dimensions: {width_px}x{height_px}")
    if tile_size_px <= 0:
        raise ValueError(f"tile_size_px must be positive, got {tile_size_px}")

    tiles: list[TileSpec] = []
    for row0 in range(0, height_px, tile_size_px):
        tile_h = min(tile_size_px, height_px - row0)
        tile_ty = float(bbox_maxy) - row0 * float(scale_m)
        for col0 in range(0, width_px, tile_size_px):
            tile_w = min(tile_size_px, width_px - col0)
            tile_tx = float(bbox_minx) + col0 * float(scale_m)
            tiles.append(
                TileSpec(
                    row_start=row0,
                    col_start=col0,
                    height=tile_h,
                    width=tile_w,
                    translate_x=tile_tx,
                    translate_y=tile_ty,
                )
            )
    return tiles


def _to_repo_rel_posix(path: Path) -> str:
    """Return forward-slash path relative to cwd when possible."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _retry_ee(
    fn: Callable[[], T],
    description: str,
    max_attempts: int = 4,
    base_delay_s: float = 2.0,
) -> T:
    """Retry transient Earth Engine / network calls with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == max_attempts:
                break
            delay = base_delay_s * (2 ** (attempt - 1))
            print(
                f"  [retry {attempt}/{max_attempts - 1}] {description} failed ({exc}); "
                f"retrying in {delay:.1f}s..."
            )
            time.sleep(delay)
    assert last_exc is not None
    raise RuntimeError(f"{description} failed after {max_attempts} attempts: {last_exc}") from last_exc


def _is_valid_existing_tif(
    tif_path: Path,
    expected_width: int,
    expected_height: int,
    expected_crs: str,
    expected_transform: Affine,
    band_names: list[str],
    expect_open_buildings: bool,
) -> tuple[bool, float, dict[str, str]]:
    """Verify an existing GeoTIFF matches the locked grid, bands, and data contract."""
    if not tif_path.exists() or tif_path.stat().st_size == 0:
        return (False, 0.0, {})

    try:
        with rasterio.open(tif_path) as ds:
            if ds.crs is None or ds.crs.to_string() != expected_crs:
                return (False, 0.0, {})
            if ds.width != expected_width or ds.height != expected_height:
                return (False, 0.0, {})
            if ds.count != len(band_names):
                return (False, 0.0, {})
            if list(ds.descriptions) != band_names:
                return (False, 0.0, {})
            if any(dtype != "float32" for dtype in ds.dtypes):
                return (False, 0.0, {})
            if ds.nodata is None or not math.isnan(float(ds.nodata)):
                return (False, 0.0, {})
            if not ds.transform.almost_equals(expected_transform, precision=1e-6):
                return (False, 0.0, {})

            arr = ds.read()
            s2_count = len(band_names) - len(AUX_BANDS)
            s2_valid = np.all(np.isfinite(arr[:s2_count]), axis=0)
            valid_frac = float(s2_valid.mean())
            if valid_frac <= 0.0:
                return (False, 0.0, {})

            ob_band = arr[-1]
            if not expect_open_buildings and not np.all(np.isnan(ob_band)):
                return (False, 0.0, {})
            if expect_open_buildings and not np.any(np.isfinite(ob_band)):
                return (False, 0.0, {})

            tags = dict(ds.tags())
            return (True, valid_frac, tags)
    except Exception:  # noqa: BLE001
        return (False, 0.0, {})


def _build_s2_composite(
    bbox_ee: ee.Geometry,
    start_iso: str,
    end_excl_iso: str,
    cfg: dict[str, Any],
) -> tuple[ee.ImageCollection, ee.Image]:
    """Build Cloud Score+ masked Sentinel-2 SR Harmonized reflectance median composite."""
    collections = cfg["gee_collections"]
    imagery = cfg["imagery"]
    s2_bands = list(imagery["sentinel2_bands"])
    cs_band = str(imagery["cloud_score_band"])
    cs_threshold = float(imagery["cloud_score_threshold"])

    s2_col = (
        ee.ImageCollection(collections["sentinel2_sr"])
        .filterBounds(bbox_ee)
        .filterDate(start_iso, end_excl_iso)
    )
    cs_col = (
        ee.ImageCollection(collections["cloud_score_plus"])
        .filterBounds(bbox_ee)
        .filterDate(start_iso, end_excl_iso)
    )
    linked = s2_col.linkCollection(cs_col, [cs_band])

    def _mask_and_scale(img: ee.Image) -> ee.Image:
        clear_mask = img.select(cs_band).gte(cs_threshold)
        return img.select(s2_bands).updateMask(clear_mask).toFloat().divide(10000.0)

    s2_median = linked.map(_mask_and_scale).median()
    return s2_col, s2_median


def _select_best_window(
    lake_id: str,
    year: int,
    bbox_ee: ee.Geometry,
    roi_ee: ee.Geometry,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Select the narrowest composite window meeting min_valid_pixel_coverage."""
    imagery = cfg["imagery"]
    s2_bands = list(imagery["sentinel2_bands"])
    crs = str(imagery["crs"])
    scale_m = int(imagery["scale_m"])
    start_mmdd = str(imagery["composite_start_mmdd"])
    end_mmdd = str(imagery["composite_end_mmdd"])
    min_cov = float(imagery["min_valid_pixel_coverage"])

    best_choice: dict[str, Any] | None = None

    for widen_days in WIDEN_STEPS_DAYS:
        start_date, end_date = compute_date_window(year, start_mmdd, end_mmdd, widen_days)
        start_iso = start_date.isoformat()
        end_iso = end_date.isoformat()
        end_excl_iso = (end_date + dt.timedelta(days=1)).isoformat()

        s2_col, s2_median = _build_s2_composite(bbox_ee, start_iso, end_excl_iso, cfg)
        s2_count_ee = s2_col.size()

        valid_img = s2_median.select(s2_bands).mask().reduce(ee.Reducer.min()).gt(0).rename("valid")
        roi_cov_ee = valid_img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi_ee,
            crs=crs,
            scale=scale_m,
            maxPixels=1e8,
            bestEffort=False,
        ).get("valid")
        bbox_cov_ee = valid_img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=bbox_ee,
            crs=crs,
            scale=scale_m,
            maxPixels=1e8,
            bestEffort=False,
        ).get("valid")

        stats = _retry_ee(
            lambda: ee.Dictionary(
                {
                    "count": s2_count_ee,
                    "roi_cov": ee.Algorithms.If(s2_count_ee.gt(0), roi_cov_ee, 0.0),
                    "bbox_cov": ee.Algorithms.If(s2_count_ee.gt(0), bbox_cov_ee, 0.0),
                }
            ).getInfo(),
            description=f"{lake_id}/{year} coverage check (±{widen_days}d)",
        )

        scene_count = int(stats.get("count") or 0)
        roi_cov = float(stats.get("roi_cov") or 0.0)
        bbox_cov = float(stats.get("bbox_cov") or 0.0)
        gate_cov = min(roi_cov, bbox_cov)

        candidate = {
            "widen_days": widen_days,
            "start_iso": start_iso,
            "end_iso": end_iso,
            "end_excl_iso": end_excl_iso,
            "scene_count": scene_count,
            "roi_cov": roi_cov,
            "bbox_cov": bbox_cov,
            "gate_cov": gate_cov,
            "s2_median": s2_median,
        }

        if best_choice is None or candidate["gate_cov"] > best_choice["gate_cov"]:
            best_choice = candidate

        if scene_count > 0 and gate_cov >= min_cov:
            return candidate

        print(
            f"  {lake_id} {year} (±{widen_days}d: {start_iso}..{end_iso}): "
            f"scenes={scene_count}, roi_cov={roi_cov:.3f}, bbox_cov={bbox_cov:.3f} < {min_cov:.2f}; "
            "widening..."
        )

    assert best_choice is not None
    return best_choice


def _build_export_image(
    s2_median: ee.Image,
    bbox_ee: ee.Geometry,
    year: int,
    start_iso: str,
    end_excl_iso: str,
    include_open_buildings: bool,
    cfg: dict[str, Any],
) -> ee.Image:
    """Assemble aligned float32 EE image stack with Sentinel-2, Dynamic World, and optional OB."""
    collections = cfg["gee_collections"]
    s2_bands = list(cfg["imagery"]["sentinel2_bands"])

    s2_img = s2_median.select(s2_bands).toFloat().unmask(_NODATA_SENTINEL)

    dw_col = (
        ee.ImageCollection(collections["dynamic_world"])
        .filterBounds(bbox_ee)
        .filterDate(start_iso, end_excl_iso)
    )
    dw_img = ee.Image(
        ee.Algorithms.If(
            dw_col.size().gt(0),
            dw_col.select("label").mode().toFloat().rename("dw_label"),
            ee.Image.constant(_NODATA_SENTINEL).toFloat().rename("dw_label"),
        )
    ).unmask(_NODATA_SENTINEL)

    stack = s2_img.addBands(dw_img)

    if include_open_buildings:
        ob_col = (
            ee.ImageCollection(collections["open_buildings_temporal"])
            .filterBounds(bbox_ee)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        )
        ob_img = ee.Image(
            ee.Algorithms.If(
                ob_col.size().gt(0),
                ob_col.select("building_presence").mosaic().toFloat().rename("ob_presence"),
                ee.Image.constant(_NODATA_SENTINEL).toFloat().rename("ob_presence"),
            )
        ).unmask(_NODATA_SENTINEL)
        stack = stack.addBands(ob_img)

    return stack


def _download_tiled_array(
    image: ee.Image,
    expected_ee_bands: int,
    bbox_minx: float,
    bbox_maxy: float,
    width_px: int,
    height_px: int,
    crs: str,
    scale_m: float,
    tile_size_px: int,
    label: str,
) -> np.ndarray:
    """Download an Earth Engine image via tiled computePixels requests stitched in memory."""
    tiles = compute_tile_specs(
        bbox_minx=bbox_minx,
        bbox_maxy=bbox_maxy,
        width_px=width_px,
        height_px=height_px,
        scale_m=scale_m,
        tile_size_px=tile_size_px,
    )
    stitched = np.full((expected_ee_bands, height_px, width_px), np.nan, dtype=np.float32)

    for tile_idx, tile in enumerate(tiles, start=1):
        request = {
            "expression": image,
            "fileFormat": "GEO_TIFF",
            "grid": {
                "dimensions": {"width": tile.width, "height": tile.height},
                "affineTransform": {
                    "scaleX": float(scale_m),
                    "shearX": 0.0,
                    "translateX": tile.translate_x,
                    "shearY": 0.0,
                    "scaleY": -float(scale_m),
                    "translateY": tile.translate_y,
                },
                "crsCode": crs,
            },
        }
        raw_bytes = _retry_ee(
            lambda req=request: ee.data.computePixels(req),
            description=f"{label} computePixels tile {tile_idx}/{len(tiles)}",
        )
        with rasterio.MemoryFile(raw_bytes) as memfile:
            with memfile.open() as ds:
                if ds.count != expected_ee_bands:
                    raise RuntimeError(
                        f"{label}: expected {expected_ee_bands} bands from GEE, got {ds.count}"
                    )
                if ds.height != tile.height or ds.width != tile.width:
                    raise RuntimeError(
                        f"{label}: tile shape mismatch ({ds.height}x{ds.width} vs "
                        f"{tile.height}x{tile.width})"
                    )
                tile_arr = ds.read().astype(np.float32, copy=False)

        invalid_mask = (tile_arr <= _NODATA_CUTOFF) | (~np.isfinite(tile_arr))
        tile_arr = np.where(invalid_mask, np.nan, tile_arr).astype(np.float32, copy=False)
        stitched[
            :,
            tile.row_start : tile.row_start + tile.height,
            tile.col_start : tile.col_start + tile.width,
        ] = tile_arr

    return stitched


def _write_geotiff_atomic(
    out_path: Path,
    array: np.ndarray,
    crs: str,
    transform: Affine,
    band_names: list[str],
    tags: dict[str, str],
) -> None:
    """Atomically write a compressed float32 GeoTIFF with band descriptions and NaN nodata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tif.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    count, height, width = array.shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": count,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": float("nan"),
        "compress": "deflate",
    }

    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.write(array)
        for idx, name in enumerate(band_names, start=1):
            dst.set_band_description(idx, name)
        dst.update_tags(**tags)

    os.replace(tmp_path, out_path)


def _save_summary_atomic(rows: list[dict[str, Any]], summary_path: Path) -> pd.DataFrame:
    """Atomically write export_summary.csv with exact column order."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    tmp_path = summary_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, summary_path)
    return df


def _load_existing_summary(summary_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load prior export_summary.csv entries keyed by (lake_id, year) for resume support."""
    if not summary_path.exists():
        return {}
    try:
        prev_df = pd.read_csv(summary_path)
    except Exception:  # noqa: BLE001
        return {}
    existing: dict[tuple[str, int], dict[str, Any]] = {}
    for _, row in prev_df.iterrows():
        key = (str(row["lake_id"]), int(row["year"]))
        existing[key] = row.to_dict()
    return existing


def _geom_to_ee_wgs84(geom_utm: BaseGeometry, src_crs: str) -> ee.Geometry:
    """Reproject a Shapely geometry from UTM to WGS84 and convert to ee.Geometry."""
    geom_wgs = gpd.GeoSeries([geom_utm], crs=src_crs).to_crs("EPSG:4326").iloc[0]
    return ee.Geometry(geom_wgs.__geo_interface__)


def export_all_imagery(
    boundaries_dir: Path,
    out_dir: Path,
    years: list[int] | None = None,
    overwrite: bool = False,
    config_path: Path = DEFAULT_CONFIG_PATH,
    tile_size_px: int = DEFAULT_TILE_SIZE_PX,
    season: str = DEFAULT_SEASON,
) -> pd.DataFrame:
    """Export aligned multi-year GeoTIFF stacks for every lake in boundaries_dir."""
    cfg = config_for_season(load_config(config_path), season)
    imagery_cfg = cfg["imagery"]
    target_crs = str(imagery_cfg["crs"])
    scale_m = int(imagery_cfg["scale_m"])
    min_cov = float(imagery_cfg["min_valid_pixel_coverage"])
    ob_max_year = int(imagery_cfg["open_buildings_max_year"])
    band_names = expected_band_names(cfg)
    s2_band_count = len(imagery_cfg["sentinel2_bands"])

    export_years = [int(y) for y in (years if years is not None else imagery_cfg["default_years"])]
    if not export_years:
        raise ValueError("At least one export year must be provided.")

    grid_csv = boundaries_dir / "lakes_locked_grid.csv"
    gpkg_path = boundaries_dir / "lakes_boundaries.gpkg"
    if not grid_csv.exists():
        raise FileNotFoundError(f"Locked grid CSV not found: {grid_csv}")
    if not gpkg_path.exists():
        raise FileNotFoundError(f"Boundaries GeoPackage not found: {gpkg_path}")

    grid_df = pd.read_csv(grid_csv)
    if grid_df.empty:
        raise ValueError(f"No lakes found in {grid_csv}")

    buf_gdf = gpd.read_file(gpkg_path, layer="buffered_roi")
    if buf_gdf.crs is None or buf_gdf.crs.to_string() != target_crs:
        raise ValueError(
            f"buffered_roi CRS mismatch: expected {target_crs}, got {buf_gdf.crs}"
        )
    roi_by_lake: dict[str, BaseGeometry] = {
        str(r["lake_id"]): r.geometry for _, r in buf_gdf.iterrows()
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "export_summary.csv"
    prior_summary = _load_existing_summary(summary_path)

    ee_initialized = False
    summary_rows: list[dict[str, Any]] = []

    for _, row in grid_df.iterrows():
        lake_id = str(row["lake_id"])
        split = str(row["split"])
        lake_crs = str(row["crs"])
        lake_scale = int(row["scale_m"])
        bbox_minx = float(row["bbox_minx"])
        bbox_miny = float(row["bbox_miny"])
        bbox_maxx = float(row["bbox_maxx"])
        bbox_maxy = float(row["bbox_maxy"])
        width_px = int(row["width_px"])
        height_px = int(row["height_px"])

        if lake_crs != target_crs:
            raise ValueError(f"{lake_id}: CRS mismatch ({lake_crs} != {target_crs})")
        if lake_scale != scale_m:
            raise ValueError(f"{lake_id}: scale mismatch ({lake_scale} != {scale_m})")
        if int(round((bbox_maxx - bbox_minx) / scale_m)) != width_px:
            raise ValueError(f"{lake_id}: width_px inconsistent with locked bbox")
        if int(round((bbox_maxy - bbox_miny) / scale_m)) != height_px:
            raise ValueError(f"{lake_id}: height_px inconsistent with locked bbox")
        if lake_id not in roi_by_lake:
            raise ValueError(f"{lake_id}: missing buffered_roi geometry in {gpkg_path}")

        transform = make_locked_transform(bbox_minx, bbox_maxy, scale_m)
        bbox_ee: ee.Geometry | None = None
        roi_ee: ee.Geometry | None = None

        for year in export_years:
            tif_path = out_dir / lake_id / f"{year}.tif"
            has_ob = year <= ob_max_year

            if not overwrite:
                is_valid, existing_cov, existing_tags = _is_valid_existing_tif(
                    tif_path=tif_path,
                    expected_width=width_px,
                    expected_height=height_px,
                    expected_crs=target_crs,
                    expected_transform=transform,
                    band_names=band_names,
                    expect_open_buildings=has_ob,
                )
                if is_valid and existing_tags.get("season", DEFAULT_SEASON) != season:
                    raise ValueError(
                        f"{tif_path} holds {existing_tags.get('season', DEFAULT_SEASON)} imagery; "
                        f"export {season} to a separate --out-dir."
                    )
                if is_valid:
                    prev = prior_summary.get((lake_id, year), {})
                    summary_rows.append(
                        {
                            "lake_id": lake_id,
                            "split": split,
                            "year": year,
                            "tif_path": _to_repo_rel_posix(tif_path),
                            "width_px": width_px,
                            "height_px": height_px,
                            "crs": target_crs,
                            "window_start": existing_tags.get(
                                "window_start", prev.get("window_start", "")
                            ),
                            "window_end": existing_tags.get(
                                "window_end", prev.get("window_end", "")
                            ),
                            "window_widened_days": int(
                                existing_tags.get(
                                    "window_widened_days", prev.get("window_widened_days", 0)
                                )
                            ),
                            "s2_scene_count": int(
                                existing_tags.get(
                                    "s2_scene_count", prev.get("s2_scene_count", -1)
                                )
                            ),
                            "valid_pixel_fraction": round(existing_cov, 4),
                            "has_open_buildings": has_ob,
                            "status": "skipped_existing",
                        }
                    )
                    print(
                        f"[skip] {lake_id}/{year}.tif already valid "
                        f"({width_px}x{height_px}, valid={existing_cov:.4f})"
                    )
                    continue

            if not ee_initialized:
                project = initialize_ee()
                if project is None:
                    raise RuntimeError(
                        "Earth Engine initialization failed. Resolve ADC credentials first."
                    )
                ee_initialized = True

            if bbox_ee is None or roi_ee is None:
                bbox_ee = ee.Geometry.Rectangle(
                    [bbox_minx, bbox_miny, bbox_maxx, bbox_maxy],
                    proj=target_crs,
                    geodesic=False,
                )
                roi_ee = _geom_to_ee_wgs84(roi_by_lake[lake_id], target_crs)

            print(f"Exporting {lake_id} | year={year} ({width_px}x{height_px} px)...")
            win = _select_best_window(
                lake_id=lake_id,
                year=year,
                bbox_ee=bbox_ee,
                roi_ee=roi_ee,
                cfg=cfg,
            )

            if win["scene_count"] == 0:
                raise RuntimeError(
                    f"No Sentinel-2 scenes found for {lake_id} in {year} even after ±30d widening."
                )

            ee_stack = _build_export_image(
                s2_median=win["s2_median"],
                bbox_ee=bbox_ee,
                year=year,
                start_iso=win["start_iso"],
                end_excl_iso=win["end_excl_iso"],
                include_open_buildings=has_ob,
                cfg=cfg,
            )
            ee_band_count = len(band_names) if has_ob else len(band_names) - 1
            ee_arr = _download_tiled_array(
                image=ee_stack,
                expected_ee_bands=ee_band_count,
                bbox_minx=bbox_minx,
                bbox_maxy=bbox_maxy,
                width_px=width_px,
                height_px=height_px,
                crs=target_crs,
                scale_m=scale_m,
                tile_size_px=tile_size_px,
                label=f"{lake_id}/{year}",
            )

            if has_ob:
                full_arr = ee_arr
            else:
                nan_ob = np.full((1, height_px, width_px), np.nan, dtype=np.float32)
                full_arr = np.concatenate([ee_arr, nan_ob], axis=0)

            s2_valid_frac = float(np.all(np.isfinite(full_arr[:s2_band_count]), axis=0).mean())
            status = "ok" if s2_valid_frac >= min_cov else "low_coverage"

            tags = {
                "lake_id": lake_id,
                "split": split,
                "year": str(year),
                "season": season,
                "window_start": str(win["start_iso"]),
                "window_end": str(win["end_iso"]),
                "window_widened_days": str(win["widen_days"]),
                "s2_scene_count": str(win["scene_count"]),
                "roi_valid_fraction": f"{win['roi_cov']:.4f}",
                "valid_pixel_fraction": f"{s2_valid_frac:.4f}",
                "has_open_buildings": str(has_ob),
            }
            _write_geotiff_atomic(
                out_path=tif_path,
                array=full_arr,
                crs=target_crs,
                transform=transform,
                band_names=band_names,
                tags=tags,
            )

            summary_rows.append(
                {
                    "lake_id": lake_id,
                    "split": split,
                    "year": year,
                    "tif_path": _to_repo_rel_posix(tif_path),
                    "width_px": width_px,
                    "height_px": height_px,
                    "crs": target_crs,
                    "window_start": win["start_iso"],
                    "window_end": win["end_iso"],
                    "window_widened_days": int(win["widen_days"]),
                    "s2_scene_count": int(win["scene_count"]),
                    "valid_pixel_fraction": round(s2_valid_frac, 4),
                    "has_open_buildings": has_ob,
                    "status": status,
                }
            )
            print(
                f"  Saved {tif_path} | window={win['start_iso']}..{win['end_iso']} "
                f"(±{win['widen_days']}d) | scenes={win['scene_count']} | "
                f"valid={s2_valid_frac:.4f} | ob={has_ob} | status={status}"
            )

        _save_summary_atomic(summary_rows, summary_path)

    summary_df = _save_summary_atomic(summary_rows, summary_path)
    print("\n=== Stage 2 Imagery Export Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved export summary: {summary_path}")
    return summary_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export aligned multi-year Sentinel-2, Dynamic World, and Open Buildings GeoTIFFs."
    )
    parser.add_argument(
        "--boundaries-dir",
        type=Path,
        required=True,
        help="Directory containing lakes_locked_grid.csv and lakes_boundaries.gpkg.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for per-lake GeoTIFFs and export_summary.csv.",
    )
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=None,
        help="Years to export (default: imagery.default_years from project_config.yaml).",
    )
    parser.add_argument(
        "--season",
        choices=("post_monsoon", "pre_monsoon"),
        default=DEFAULT_SEASON,
        help="Composite window from imagery.seasons (default: post_monsoon, Jan 15 - Mar 15).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-export and overwrite existing valid GeoTIFFs.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to project_config.yaml.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=DEFAULT_TILE_SIZE_PX,
        help="Maximum tile width/height in pixels per computePixels request (default: 512).",
    )
    args = parser.parse_args(argv)

    export_all_imagery(
        boundaries_dir=args.boundaries_dir,
        out_dir=args.out_dir,
        years=args.years,
        overwrite=args.overwrite,
        config_path=args.config,
        tile_size_px=args.tile_size,
        season=args.season,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
