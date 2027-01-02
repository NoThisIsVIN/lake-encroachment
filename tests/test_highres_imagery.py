"""Tests for src.data.highres_imagery (Esri Wayback sub-meter renderer + Sentinel-2 NIR)."""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests
import shapely
from PIL import Image
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Polygon, box

from src.data import highres_imagery as hi

REPO_ROOT = Path(__file__).resolve().parent.parent
FULL_BOUNDARIES_DIR = REPO_ROOT / "data" / "manifests" / "full_boundaries"
FULL_CANDIDATES_CSV = REPO_ROOT / "data" / "patches" / "full" / "candidates.csv"
PATCH1_PAIR_ID = "chennai_ayanambakkam_lake_2021_2023_2025_r0048_c0066"


def _make_jpeg_bytes(color: tuple[int, int, int] = (40, 110, 80)) -> bytes:
    """Create a valid 256x256 JPEG tile payload for mocked HTTP tests."""
    img = Image.new("RGB", (hi.TILE_SIZE_PX, hi.TILE_SIZE_PX), color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_synthetic_boundaries(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Build a minimal synthetic EPSG:32644 GeoPackage + locked grid CSV."""
    bdir = tmp_path / "data" / "manifests" / "demo_boundaries"
    bdir.mkdir(parents=True, exist_ok=True)

    # Synthetic lake near Chennai in EPSG:32644
    minx, miny = 405000.0, 1445000.0
    maxx, maxy = 406280.0, 1446280.0  # 128 x 128 px @ 10 m

    # Core lake with an interior island hole to test interior ring extraction
    island = [(405550.0, 1445550.0), (405650.0, 1445550.0), (405650.0, 1445650.0), (405550.0, 1445650.0)]
    core_poly = Polygon(
        [(405200.0, 1445200.0), (406080.0, 1445200.0), (406080.0, 1446080.0), (405200.0, 1446080.0)],
        holes=[island],
    )
    buf_poly = core_poly.buffer(100.0)

    grid_row = {
        "lake_id": "demo_lake",
        "name": "Demo Lake",
        "region": "chennai",
        "split": "train",
        "osm_area_ha": 70.0,
        "jrc_area_ha": 72.0,
        "core_area_ha": 76.0,
        "buffered_area_ha": 120.0,
        "bbox_minx": minx,
        "bbox_miny": miny,
        "bbox_maxx": maxx,
        "bbox_maxy": maxy,
        "width_px": 128,
        "height_px": 128,
        "approx_patches_64": 4,
        "crs": "EPSG:32644",
        "scale_m": 10,
    }
    pd.DataFrame([grid_row]).to_csv(bdir / "lakes_locked_grid.csv", index=False)

    gpkg_path = bdir / "lakes_boundaries.gpkg"
    gpd.GeoDataFrame([{**grid_row, "geometry": core_poly}], crs="EPSG:32644").to_file(
        gpkg_path, layer="core_lake", driver="GPKG"
    )
    gpd.GeoDataFrame([{**grid_row, "geometry": buf_poly}], crs="EPSG:32644").to_file(
        gpkg_path, layer="buffered_roi", driver="GPKG"
    )

    candidate_row = {
        "pair_id": "demo_lake_2021_2023_2025_r0032_c0032",
        "lake_id": "demo_lake",
        "lake_name": "Demo Lake",
        "region": "chennai",
        "split": "train",
        "t1_year": 2021,
        "t2_year": 2023,
        "t3_year": 2025,
        "row_px": 32,
        "col_px": 32,
    }
    return bdir, candidate_row


class _FakeResponse:
    """Minimal requests.Response stub for deterministic offline tests."""

    def __init__(self, *, content: bytes = b"", json_data: Any = None, status_code: int = 200) -> None:
        self.content = content
        self._json_data = json_data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json_data


# ---------------------------------------------------------------------------
# 1. Boundaries resolution, geometry caching & compute_patch_utm_box math
# ---------------------------------------------------------------------------


def test_resolve_boundaries_dir_exact_and_fallback(tmp_path: Path) -> None:
    full_dir = tmp_path / "data" / "manifests" / "full_boundaries"
    pilot_dir = tmp_path / "data" / "manifests" / "pilot_boundaries"
    full_dir.mkdir(parents=True)
    pilot_dir.mkdir(parents=True)

    # Nothing exists yet -> None
    assert hi.resolve_boundaries_dir("pilot", repo_root=tmp_path) is None

    # Only full_boundaries has gpkg -> falls back to full_boundaries
    (full_dir / "lakes_boundaries.gpkg").write_bytes(b"gpkg")
    assert hi.resolve_boundaries_dir("pilot", repo_root=tmp_path) == full_dir
    assert hi.resolve_boundaries_dir("custom", repo_root=tmp_path) == full_dir
    assert hi.resolve_boundaries_dir("full", repo_root=tmp_path) == full_dir

    # Once pilot_boundaries has gpkg -> exact match wins
    (pilot_dir / "lakes_boundaries.gpkg").write_bytes(b"gpkg")
    assert hi.resolve_boundaries_dir("pilot", repo_root=tmp_path) == pilot_dir


def test_compute_patch_utm_box_exact_vs_locked_grid() -> None:
    grid_csv = FULL_BOUNDARIES_DIR / "lakes_locked_grid.csv"
    if not grid_csv.is_file():
        pytest.skip("full_boundaries/lakes_locked_grid.csv not present")

    grid_df = pd.read_csv(grid_csv)
    row = grid_df.loc[grid_df["lake_id"] == "chennai_ayanambakkam_lake"].iloc[0].to_dict()

    # Patch #1: r=48, c=66, patch_px=64, scale_m=10
    pbox = hi.compute_patch_utm_box(row, row_px=48, col_px=66, patch_px=64)
    minx, miny, maxx, maxy = pbox.bounds

    assert minx == pytest.approx(float(row["bbox_minx"]) + 66 * 10.0)
    assert maxx == pytest.approx(minx + 640.0)
    assert maxy == pytest.approx(float(row["bbox_maxy"]) - 48 * 10.0)
    assert miny == pytest.approx(maxy - 640.0)
    assert (maxx - minx) == pytest.approx(640.0)
    assert (maxy - miny) == pytest.approx(640.0)
    assert pbox.area == pytest.approx(640.0 * 640.0)

    # Cross-check patch center against candidates.csv center_lat / center_lon if available
    if FULL_CANDIDATES_CSV.is_file():
        cand_df = pd.read_csv(FULL_CANDIDATES_CSV)
        patch1 = cand_df.loc[cand_df["pair_id"] == PATCH1_PAIR_ID].iloc[0]
        tr = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True)
        cx, cy = pbox.centroid.x, pbox.centroid.y
        lon, lat = tr.transform(cx, cy)
        assert lat == pytest.approx(float(patch1["center_lat"]), abs=1e-5)
        assert lon == pytest.approx(float(patch1["center_lon"]), abs=1e-5)

    with pytest.raises(ValueError):
        hi.compute_patch_utm_box(row, row_px=0, col_px=0, patch_px=0)


def test_load_lake_geometries_caching_and_mtime_invalidation(tmp_path: Path) -> None:
    bdir, _ = _make_synthetic_boundaries(tmp_path)
    hi._load_boundaries_bundle.cache_clear()

    core1, buf1, grid1 = hi.load_lake_geometries(bdir, "demo_lake")
    assert not core1.is_empty
    assert buf1.area > core1.area
    assert grid1["lake_id"] == "demo_lake"
    info_after_first = hi._load_boundaries_bundle.cache_info()
    assert info_after_first.misses == 1

    # Second call hits LRU cache
    grid1["lake_id"] = "mutated_copy"
    core2, buf2, grid2 = hi.load_lake_geometries(bdir, "demo_lake")
    info_after_second = hi._load_boundaries_bundle.cache_info()
    assert info_after_second.hits == 1
    assert grid2["lake_id"] == "demo_lake"  # returned copy protected cache
    assert core2.equals(core1)
    assert buf2.equals(buf1)

    # Touching CSV mtime invalidates cache
    csv_path = bdir / "lakes_locked_grid.csv"
    st = csv_path.stat()
    os.utime(csv_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    hi.load_lake_geometries(bdir, "demo_lake")
    assert hi._load_boundaries_bundle.cache_info().misses == 2

    with pytest.raises(KeyError):
        hi.load_lake_geometries(bdir, "nonexistent_lake")


# ---------------------------------------------------------------------------
# 2. Mercator tile coordinate round-trip & geom_to_px_rings accuracy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zoom", [14, 15, 16, 17, 18])
def test_mercator_tile_xy_roundtrip(zoom: int) -> None:
    # Representative Chennai + Guntur UTM Zone 44N points projected to EPSG:3857
    tr = Transformer.from_crs("EPSG:32644", "EPSG:3857", always_xy=True)
    utm_pts = [
        (406330.0, 1445960.0),  # Ayanambakkam Lake, Chennai
        (353530.0, 1894560.0),  # Pullareddy Cheruvu, Suryapet
        (407340.0, 1828900.0),  # Krosuru Cheruvu, Palnadu
    ]
    for ux, uy in utm_pts:
        mx, my = tr.transform(ux, uy)
        tx, ty = hi.mercator_to_tile_xy(mx, my, zoom)
        mx_rt, my_rt = hi.tile_xy_to_mercator(tx, ty, zoom)
        assert mx_rt == pytest.approx(mx, abs=1e-7)
        assert my_rt == pytest.approx(my, abs=1e-7)
        assert 0.0 <= tx <= float(1 << zoom)
        assert 0.0 <= ty <= float(1 << zoom)


def test_geom_to_px_rings_accuracy_and_holes() -> None:
    zoom = 17
    # Build a Mercator square exactly spanning 2 tiles wide x 2 tiles tall
    tx0, ty0 = 94700.0, 60800.0
    mx0, my_top = hi.tile_xy_to_mercator(tx0, ty0, zoom)
    mx1, my_bot = hi.tile_xy_to_mercator(tx0 + 2.0, ty0 + 2.0, zoom)

    # Quarter-tile inner hole
    hx0, hy_top = hi.tile_xy_to_mercator(tx0 + 0.5, ty0 + 0.5, zoom)
    hx1, hy_bot = hi.tile_xy_to_mercator(tx0 + 1.5, ty0 + 1.5, zoom)

    outer = [(mx0, my_bot), (mx1, my_bot), (mx1, my_top), (mx0, my_top)]
    hole = [(hx0, hy_bot), (hx1, hy_bot), (hx1, hy_top), (hx0, hy_top)]
    poly_with_hole = Polygon(outer, holes=[hole])
    multi = MultiPolygon([poly_with_hole, box(mx0, my_bot, hx0, hy_bot)])

    crop_gx0 = tx0 * hi.TILE_SIZE_PX
    crop_gy0 = ty0 * hi.TILE_SIZE_PX
    # Scale 512 mosaic px -> 256 output px (scale = 0.5)
    rings = hi.geom_to_px_rings(multi, zoom, crop_gx0, crop_gy0, scale_x=0.5, scale_y=0.5)
    # 1 exterior + 1 interior from poly_with_hole, plus 1 exterior from second poly
    assert len(rings) == 3

    ext_xs = [p[0] for p in rings[0]]
    ext_ys = [p[1] for p in rings[0]]
    assert min(ext_xs) == pytest.approx(0.0, abs=1e-6)
    assert max(ext_xs) == pytest.approx(256.0, abs=1e-6)
    assert min(ext_ys) == pytest.approx(0.0, abs=1e-6)
    assert max(ext_ys) == pytest.approx(256.0, abs=1e-6)

    hole_xs = [p[0] for p in rings[1]]
    hole_ys = [p[1] for p in rings[1]]
    assert min(hole_xs) == pytest.approx(64.0, abs=1e-6)
    assert max(hole_xs) == pytest.approx(192.0, abs=1e-6)
    assert min(hole_ys) == pytest.approx(64.0, abs=1e-6)
    assert max(hole_ys) == pytest.approx(192.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Wayback release selection (cached config + offline fallback)
# ---------------------------------------------------------------------------


def test_get_wayback_releases_offline_fallback(tmp_path: Path) -> None:
    cache_dir = tmp_path / "wayback_cache"
    with patch("requests.Session.get", side_effect=requests.ConnectionError("offline")):
        rels = hi.get_wayback_releases([2019, 2021, 2023, 2025, 2026, 2022], cache_dir=cache_dir)

    assert rels[2019]["id"] == "25944"
    assert rels[2019]["date"] == "2019-01-31"
    assert rels[2021]["id"] == "1049"
    assert rels[2021]["date"] == "2021-01-13"
    assert rels[2023]["id"] == "11475"
    assert rels[2023]["date"] == "2023-01-11"
    assert rels[2025]["id"] == "36557"
    assert rels[2025]["date"] == "2025-01-30"
    assert rels[2026]["id"] == "22252"
    assert rels[2026]["date"] == "2026-01-29"
    # Non-listed year (2022) gracefully maps to nearest fallback without raising
    assert rels[2022]["id"] in {"1049", "11475"}
    for yr, info in rels.items():
        assert "{level}" in info["template"]
        assert "{row}" in info["template"]
        assert "{col}" in info["template"]


def test_get_wayback_releases_selects_closest_feb15_and_caches_json(tmp_path: Path) -> None:
    cache_dir = tmp_path / "wayback_cache"
    fake_cfg = {
        "100": {
            "itemTitle": "World Imagery (Wayback 2021-01-13)",
            "itemURL": "https://example.invalid/tile/100/{level}/{row}/{col}",
        },
        "101": {
            "itemTitle": "World Imagery (Wayback 2021-02-20)",
            "itemURL": "https://example.invalid/tile/101/{level}/{row}/{col}",
        },
        "102": {
            "itemTitle": "World Imagery (Wayback 2021-07-01)",
            "itemURL": "https://example.invalid/tile/102/{level}/{row}/{col}",
        },
        "200": {
            "itemTitle": "World Imagery (Wayback 2023-02-14)",
            "itemURL": "https://example.invalid/tile/200/{level}/{row}/{col}",
        },
    }

    with patch(
        "requests.Session.get",
        return_value=_FakeResponse(json_data=fake_cfg),
    ) as mock_get:
        rels = hi.get_wayback_releases([2021, 2023], cache_dir=cache_dir)
        assert mock_get.call_count == 1

    assert rels[2021]["id"] == "101"
    assert rels[2021]["date"] == "2021-02-20"
    assert rels[2023]["id"] == "200"
    assert rels[2023]["date"] == "2023-02-14"
    assert (cache_dir / "waybackconfig.json").is_file()

    # Second call reads from cached waybackconfig.json without calling session.get
    with patch(
        "requests.Session.get",
        side_effect=AssertionError("Should have used cached waybackconfig.json"),
    ):
        rels_cached = hi.get_wayback_releases([2021, 2023], cache_dir=cache_dir)
    assert rels_cached == rels


# ---------------------------------------------------------------------------
# 4. Mocked rendering: tight / context / overview + overlays off + failed tiles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("view_mode", ["tight", "context", "overview"])
def test_render_highres_strip_all_modes_mocked_and_cached(
    tmp_path: Path, view_mode: str
) -> None:
    bdir, candidate_row = _make_synthetic_boundaries(tmp_path)
    cache_dir = tmp_path / "tiles_cache"
    tile_bytes = _make_jpeg_bytes((45, 95, 70))

    def _fake_get(url: str, **kwargs: Any) -> _FakeResponse:
        if "waybackconfig.json" in url:
            raise requests.ConnectionError("use fallback releases")
        return _FakeResponse(content=tile_bytes)

    with patch("requests.Session.get", side_effect=_fake_get):
        png1, meta1 = hi.render_highres_strip(
            candidate_row,
            bdir,
            view_mode=view_mode,
            show_overlays=True,
            cache_dir=cache_dir,
        )

    assert png1.startswith(b"\x89PNG\r\n\x1a\n")
    img1 = Image.open(io.BytesIO(png1))
    assert img1.width >= 760
    assert img1.height > 200

    expected_keys = {
        "view_mode",
        "years",
        "release_dates",
        "zoom",
        "high_detail",
        "tiles_total",
        "tiles_cached",
        "tiles_fetched",
        "failed_tiles",
        "show_overlays",
    }
    assert expected_keys.issubset(meta1.keys())
    assert meta1["view_mode"] == view_mode
    assert meta1["show_overlays"] is True
    assert meta1["high_detail"] is False
    assert meta1["failed_tiles"] == 0
    assert meta1["tiles_fetched"] == meta1["tiles_total"]
    assert meta1["tiles_cached"] == 0
    if view_mode == "tight":
        assert meta1["zoom"] == 16
        assert meta1["years"] == [2021, 2023, 2025]
    elif view_mode == "context":
        assert meta1["zoom"] == 15
        assert meta1["years"] == [2021, 2023, 2025]
    else:
        assert meta1["zoom"] in (14, 15, 16)
        assert meta1["years"] == [2025]

    # Second render hits disk cache 100% (no tile HTTP calls)
    def _fail_on_tile_get(url: str, **kwargs: Any) -> _FakeResponse:
        if "waybackconfig.json" in url:
            raise requests.ConnectionError("use fallback releases")
        raise AssertionError(f"Expected cached tile, got network call: {url}")

    with patch("requests.Session.get", side_effect=_fail_on_tile_get):
        png2, meta2 = hi.render_highres_strip(
            candidate_row,
            bdir,
            view_mode=view_mode,
            show_overlays=True,
            cache_dir=cache_dir,
        )

    assert png2.startswith(b"\x89PNG\r\n\x1a\n")
    assert meta2["tiles_cached"] == meta2["tiles_total"]
    assert meta2["tiles_fetched"] == 0
    assert meta2["failed_tiles"] == 0


def test_reference_layer_toggles_draw_osm_and_jrc(tmp_path: Path) -> None:
    bdir, candidate_row = _make_synthetic_boundaries(tmp_path)
    tile = _make_jpeg_bytes((35, 60, 45))

    def _ok_get(url: str, **kwargs: Any) -> _FakeResponse:
        if "waybackconfig.json" in url:
            raise requests.ConnectionError("fallback")
        return _FakeResponse(content=tile)

    def _render(layers: tuple[str, ...], **kwargs: Any) -> tuple[bytes, dict[str, Any]]:
        with patch("requests.Session.get", side_effect=_ok_get):
            return hi.render_highres_strip(
                candidate_row, bdir, view_mode="overview", reference_layers=layers,
                cache_dir=tmp_path / "tiles", **kwargs,
            )

    # GeoPackages built before refinement have no comparison layers: skipped, never an error.
    assert hi.load_reference_geometries(bdir, "demo_lake") == {}
    base_png, base_meta = _render(())
    missing_png, missing_meta = _render(("osm_lake", "jrc_historical"))
    assert base_meta["reference_layers"] == missing_meta["reference_layers"] == []
    assert missing_png == base_png

    core, _, _ = hi.load_lake_geometries(bdir, "demo_lake")
    for layer, geom in (("osm_lake", core.buffer(-60.0)), ("jrc_historical", core.buffer(60.0))):
        gpd.GeoDataFrame([{"lake_id": "demo_lake", "geometry": geom}], crs="EPSG:32644").to_file(
            bdir / "lakes_boundaries.gpkg", layer=layer, driver="GPKG"
        )
    # Force a new mtime so coarse filesystem clocks cannot hide the cache invalidation.
    stat = (bdir / "lakes_boundaries.gpkg").stat()
    os.utime(bdir / "lakes_boundaries.gpkg", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))

    osm_png, osm_meta = _render(("osm_lake",))
    both_png, both_meta = _render(("jrc_historical", "osm_lake"))
    assert osm_meta["reference_layers"] == ["osm_lake"]
    assert both_meta["reference_layers"] == ["osm_lake", "jrc_historical"]
    assert len({base_png, osm_png, both_png}) == 3
    _, hidden_meta = _render(("osm_lake",), show_overlays=False, show_patch_box=False)
    assert hidden_meta["show_overlays"] is False

    with pytest.raises(ValueError, match="reference_layers"):
        _render(("core_lake",))


def test_render_highres_strip_overlays_toggle_and_failed_tile_fallback(tmp_path: Path) -> None:
    bdir, candidate_row = _make_synthetic_boundaries(tmp_path)
    cache_dir = tmp_path / "tiles_cache"
    uniform_tile = _make_jpeg_bytes((35, 60, 45))

    def _ok_get(url: str, **kwargs: Any) -> _FakeResponse:
        if "waybackconfig.json" in url:
            raise requests.ConnectionError("fallback")
        return _FakeResponse(content=uniform_tile)

    with patch("requests.Session.get", side_effect=_ok_get):
        png_on, meta_on = hi.render_highres_strip(
            candidate_row, bdir, view_mode="tight", show_overlays=True, cache_dir=cache_dir
        )
        png_off, meta_off = hi.render_highres_strip(
            candidate_row, bdir, view_mode="tight", show_overlays=False, cache_dir=cache_dir
        )

    assert meta_on["show_overlays"] is True
    assert meta_off["show_overlays"] is False
    # Rendered images must visibly differ when overlays are toggled off
    arr_on = np.asarray(Image.open(io.BytesIO(png_on)))
    arr_off = np.asarray(Image.open(io.BytesIO(png_off)))
    assert arr_on.shape == arr_off.shape
    assert not np.array_equal(arr_on, arr_off)

    # Verify failed tiles never crash, increment failed_tiles, and do NOT poison cache
    empty_cache = tmp_path / "failing_cache"
    call_counter = {"n": 0}

    def _partial_fail_get(url: str, **kwargs: Any) -> _FakeResponse:
        if "waybackconfig.json" in url:
            raise requests.ConnectionError("fallback")
        call_counter["n"] += 1
        if call_counter["n"] % 2 == 0:
            raise requests.Timeout("simulated timeout")
        return _FakeResponse(content=uniform_tile)

    with patch("requests.Session.get", side_effect=_partial_fail_get):
        png_fail, meta_fail = hi.render_highres_strip(
            candidate_row, bdir, view_mode="overview", show_overlays=True, cache_dir=empty_cache
        )

    assert png_fail.startswith(b"\x89PNG\r\n\x1a\n")
    assert meta_fail["failed_tiles"] > 0
    assert (
        meta_fail["tiles_cached"] + meta_fail["tiles_fetched"] + meta_fail["failed_tiles"]
        == meta_fail["tiles_total"]
    )
    # Cached tiles on disk must equal only the successful fetches (no poisoned failed tiles)
    cached_jpgs = list(empty_cache.rglob("*.jpg"))
    assert len(cached_jpgs) == meta_fail["tiles_fetched"]

    with pytest.raises(ValueError):
        hi.render_highres_strip(candidate_row, bdir, view_mode="invalid_mode", cache_dir=empty_cache)


# ---------------------------------------------------------------------------
# 5. Sentinel-2 False-Color NIR (B8-B4-B3) helper
# ---------------------------------------------------------------------------


def test_render_sentinel2_false_color_strip_missing_returns_none(tmp_path: Path) -> None:
    cand = {"lake_name": "Test Lake", "t1_year": 2021, "t2_year": 2023, "split": "train"}
    assert hi.render_sentinel2_false_color_strip(tmp_path / "does_not_exist.npz", cand) is None
    assert hi.render_sentinel2_false_color_strip("", cand) is None
    assert hi.render_sentinel2_false_color_strip(float("nan"), cand) is None  # type: ignore[arg-type]


def test_render_sentinel2_false_color_strip_synthetic_and_real_npz(tmp_path: Path) -> None:
    # Synthetic .npz with open water (low NIR) in t1 and bright weeds (high B8) in t2
    t1_s2 = np.full((7, 64, 64), 0.04, dtype=np.float32)
    t2_s2 = t1_s2.copy()
    t2_s2[3, 16:48, 16:48] = 0.42  # High B8 (NIR) -> bright crimson red in False-Color NIR
    t1_idx = np.zeros((3, 64, 64), dtype=np.float32)
    t1_idx[0, :, :] = 0.40  # water NDWI
    t2_idx = t1_idx.copy()
    t2_idx[0, 16:48, 16:48] = -0.20  # water loss
    lake_mask = np.zeros((64, 64), dtype=np.uint8)
    lake_mask[10:54, 10:54] = 1

    npz_path = tmp_path / "synthetic_patch.npz"
    np.savez_compressed(
        npz_path,
        t1_s2=t1_s2,
        t2_s2=t2_s2,
        t1_indices=t1_idx,
        t2_indices=t2_idx,
        lake_mask=lake_mask,
    )
    cand = {"lake_name": "Synthetic Lake", "t1_year": 2021, "t2_year": 2023, "split": "train"}
    png_bytes = hi.render_sentinel2_false_color_strip(npz_path, cand)
    assert png_bytes is not None
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    img = Image.open(io.BytesIO(png_bytes))
    assert img.width == 3 * 256 + 4 * 12
    assert img.height > 256

    # Also test against a real local .npz if present in data/patches/full/arrays/
    if FULL_CANDIDATES_CSV.is_file():
        cand_df = pd.read_csv(FULL_CANDIDATES_CSV)
        patch1 = cand_df.loc[cand_df["pair_id"] == PATCH1_PAIR_ID].iloc[0].to_dict()
        real_npz = REPO_ROOT / str(patch1["array_path"])
        if real_npz.is_file():
            real_png = hi.render_sentinel2_false_color_strip(
                patch1["array_path"], patch1, repo_root=REPO_ROOT
            )
            assert real_png is not None
            assert real_png.startswith(b"\x89PNG\r\n\x1a\n")
            real_img = Image.open(io.BytesIO(real_png))
            assert real_img.width == 3 * 256 + 4 * 12


# ---------------------------------------------------------------------------
# 6. Live Esri Wayback integration smoke check (skips cleanly only if offline)
# ---------------------------------------------------------------------------


def test_high_detail_zoom_levels_session_pool_and_prefetch(tmp_path: Path) -> None:
    bdir, candidate_row = _make_synthetic_boundaries(tmp_path)
    cache_dir = tmp_path / "hd_cache"
    tile_bytes = _make_jpeg_bytes((40, 85, 65))

    s1 = hi._get_http_session()
    s2 = hi._get_http_session()
    assert isinstance(s1, requests.Session)
    assert s1 is s2

    def _ok_get(url: str, **kwargs: Any) -> _FakeResponse:
        if "waybackconfig.json" in url:
            raise requests.ConnectionError("fallback")
        return _FakeResponse(content=tile_bytes)

    with patch("requests.Session.get", side_effect=_ok_get):
        _, meta_t16 = hi.render_highres_strip(
            candidate_row, bdir, view_mode="tight", high_detail=False, cache_dir=cache_dir
        )
        _, meta_t17 = hi.render_highres_strip(
            candidate_row, bdir, view_mode="tight", high_detail=True, cache_dir=cache_dir
        )
        _, meta_c15 = hi.render_highres_strip(
            candidate_row, bdir, view_mode="context", high_detail=False, cache_dir=cache_dir
        )
        _, meta_c16 = hi.render_highres_strip(
            candidate_row, bdir, view_mode="context", high_detail=True, cache_dir=cache_dir
        )

    assert meta_t16["zoom"] == 16 and meta_t16["high_detail"] is False
    assert meta_t17["zoom"] == 17 and meta_t17["high_detail"] is True
    assert meta_c15["zoom"] == 15 and meta_c15["high_detail"] is False
    assert meta_c16["zoom"] == 16 and meta_c16["high_detail"] is True

    # Prefetcher warms up to 3 rows on a daemon thread and swallows errors gracefully
    seen_ids: list[str] = []

    def _fake_render(row: Any, *args: Any, **kwargs: Any) -> tuple[bytes, dict[str, Any]]:
        pid = str(row["pair_id"])
        seen_ids.append(pid)
        if pid == "p2":
            raise RuntimeError("transient error")
        return b"", {}

    rows = [{"pair_id": f"p{i}"} for i in range(5)]
    with patch("src.data.highres_imagery.render_highres_strip", side_effect=_fake_render):
        thread = hi.prefetch_highres_patches(
            rows, bdir, view_mode="tight", show_overlays=True, high_detail=False, cache_dir=cache_dir
        )
        assert thread is not None
        thread.join(timeout=5.0)
        assert not thread.is_alive()

    assert seen_ids == ["p0", "p1", "p2"]


def test_live_wayback_patch1_render_and_cache_hit(tmp_path: Path) -> None:
    if not (FULL_BOUNDARIES_DIR / "lakes_boundaries.gpkg").is_file() or not FULL_CANDIDATES_CSV.is_file():
        pytest.skip("Full boundaries or candidates.csv not present locally")

    # Quick connectivity check so offline CI environments skip cleanly
    try:
        probe = requests.head(hi.WAYBACK_CONFIG_URL, timeout=5.0)
        probe.raise_for_status()
    except requests.RequestException as exc:
        pytest.skip(f"Offline or Wayback unreachable: {exc}")

    cand_df = pd.read_csv(FULL_CANDIDATES_CSV)
    patch1 = cand_df.loc[cand_df["pair_id"] == PATCH1_PAIR_ID].iloc[0].to_dict()
    cache_dir = tmp_path / "live_wayback_cache"

    png1, meta1 = hi.render_highres_strip(
        patch1,
        FULL_BOUNDARIES_DIR,
        view_mode="tight",
        show_overlays=True,
        high_detail=True,
        cache_dir=cache_dir,
        timeout_s=12.0,
    )
    assert png1.startswith(b"\x89PNG\r\n\x1a\n")
    assert meta1["view_mode"] == "tight"
    assert meta1["zoom"] == 17
    assert meta1["failed_tiles"] == 0
    assert meta1["tiles_fetched"] == meta1["tiles_total"]
    assert meta1["tiles_cached"] == 0
    assert len(meta1["release_dates"]) == 3

    img = Image.open(io.BytesIO(png1))
    assert img.width == 3 * 420 + 4 * 12

    # Second render on same cache_dir must hit disk cache 100%
    t0 = time.perf_counter()
    png2, meta2 = hi.render_highres_strip(
        patch1,
        FULL_BOUNDARIES_DIR,
        view_mode="tight",
        show_overlays=True,
        high_detail=True,
        cache_dir=cache_dir,
        timeout_s=12.0,
    )
    elapsed_s = time.perf_counter() - t0
    assert png2.startswith(b"\x89PNG\r\n\x1a\n")
    assert meta2["tiles_cached"] == meta2["tiles_total"]
    assert meta2["tiles_fetched"] == 0
    assert meta2["failed_tiles"] == 0
    assert elapsed_s < 5.0
