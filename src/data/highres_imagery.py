"""Sub-meter historical imagery renderer (Esri World Imagery Wayback) and Sentinel-2 NIR helper.

Provides:
- Exact EPSG:32644 -> EPSG:3857 Web Mercator projection of locked lake boundaries
  (core_lake, buffered_roi, optional osm_lake / jrc_historical references) and 640 m x 640 m
  patch boxes.
- Local atomic disk tile cache under ``cache/wayback_tiles/`` (gitignored) with
  parallel tile fetching and graceful offline / failed-tile fallbacks.
- Three inspection view modes: ``"tight"`` (+150 m, z17), ``"context"`` (+350 m, z16),
  and ``"overview"`` (whole lake +150 m, auto z16/z15/z14).
- Optional Sentinel-2 10 m False-Color NIR (B8-B4-B3) + NDWI diff renderer from local
  ``.npz`` patch arrays.

Never uses Google Earth scraping, ``ee.Authenticate()``, or deprecated Earth Engine APIs.
"""

from __future__ import annotations

import functools
import io
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import requests
from requests.adapters import HTTPAdapter
import shapely
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from shapely.geometry import box as shapely_box
from shapely.geometry.base import BaseGeometry

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WAYBACK_CACHE_DIR = Path("cache/wayback_tiles")
VALID_VIEW_MODES: tuple[str, ...] = ("tight", "context", "overview")
# Optional GeoPackage layers that can be drawn next to the refined core_lake for comparison.
REFERENCE_LAYERS: tuple[str, ...] = ("osm_lake", "jrc_historical")

DEFAULT_UTM_CRS = "EPSG:32644"
WEB_MERCATOR_CRS = "EPSG:3857"
WEB_MERCATOR_HALF_WORLD = 20037508.342789244
TILE_SIZE_PX = 256

WAYBACK_CONFIG_URL = (
    "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
)
WAYBACK_TILE_URL_TEMPLATE = (
    "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/"
    "WMTS/1.0.0/default028mm/MapServer/tile/{release_id}/{level}/{row}/{col}"
)

# Verified built-in post-monsoon Wayback releases for offline / timeout resilience
FALLBACK_WAYBACK_RELEASES: dict[int, dict[str, str]] = {
    2019: {
        "date": "2019-01-31",
        "id": "25944",
        "template": WAYBACK_TILE_URL_TEMPLATE.format(
            release_id="25944", level="{level}", row="{row}", col="{col}"
        ),
    },
    2021: {
        "date": "2021-01-13",
        "id": "1049",
        "template": WAYBACK_TILE_URL_TEMPLATE.format(
            release_id="1049", level="{level}", row="{row}", col="{col}"
        ),
    },
    2023: {
        "date": "2023-01-11",
        "id": "11475",
        "template": WAYBACK_TILE_URL_TEMPLATE.format(
            release_id="11475", level="{level}", row="{row}", col="{col}"
        ),
    },
    2025: {
        "date": "2025-01-30",
        "id": "36557",
        "template": WAYBACK_TILE_URL_TEMPLATE.format(
            release_id="36557", level="{level}", row="{row}", col="{col}"
        ),
    },
    2026: {
        "date": "2026-01-29",
        "id": "22252",
        "template": WAYBACK_TILE_URL_TEMPLATE.format(
            release_id="22252", level="{level}", row="{row}", col="{col}"
        ),
    },
}

_CONFIG_MAX_AGE_SECONDS = 7 * 24 * 3600
_MAX_FETCH_WORKERS = 16
_OVERVIEW_MAX_TILES = 36
_USER_AGENT = "agentic-lake-encroachment/0.1 (academic research; Esri Wayback WMTS)"
_DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")

_SESSION_LOCK = threading.Lock()
_HTTP_SESSION: requests.Session | None = None
_PREFETCH_LOCK = threading.Lock()
_PREFETCH_IN_FLIGHT: set[tuple[str, str, bool]] = set()


def _get_http_session() -> requests.Session:
    """Return a shared thread-safe Keep-Alive requests.Session with pooled connections."""
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        with _SESSION_LOCK:
            if _HTTP_SESSION is None:
                session = requests.Session()
                adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
                session.mount("https://", adapter)
                session.mount("http://", adapter)
                session.headers.update({"User-Agent": _USER_AGENT})
                _HTTP_SESSION = session
    return _HTTP_SESSION

# Visual palette (matching Sentinel-2 verification preview dark slate aesthetic)
_BG_CANVAS = (24, 28, 36)
_BG_BAR = (15, 23, 42)
_BORDER_COLOR = (71, 85, 105)
_TEXT_PRIMARY = (248, 250, 252)
_TEXT_SECONDARY = (226, 232, 240)
_TEXT_MUTED = (203, 213, 225)

# Overlay styles (exact RGB + widths from specification)
_COLOR_BUFFERED_ROI = (251, 146, 60)   # Orange dashed, width 2
_WIDTH_BUFFERED_ROI = 2
_COLOR_CORE_LAKE = (0, 229, 255)       # Cyan solid, width 2
_WIDTH_CORE_LAKE = 2
_COLOR_PATCH_BOX = (250, 204, 21)      # Yellow dashed, width 3
_WIDTH_PATCH_BOX = 3
_REFERENCE_STYLES: dict[str, tuple[str, tuple[int, int, int], bool]] = {
    # layer -> (legend label, color, dashed)
    "osm_lake": ("osm_lake (smooth OSM)", (244, 114, 182), False),        # Pink solid
    "jrc_historical": ("jrc_historical (30 m)", (192, 132, 252), True),  # Purple dashed
}


_LEGEND_ROW_H = 22


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load Pillow default scalable font (Pillow >= 10.3) with safe fallback."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@functools.lru_cache(maxsize=16)
def _get_transformer(src_crs: str, dst_crs: str) -> Transformer:
    """Return a cached always-XY pyproj Transformer."""
    return Transformer.from_crs(src_crs, dst_crs, always_xy=True)


def resolve_boundaries_dir(run_name: str, repo_root: Path = REPO_ROOT) -> Path | None:
    """Resolve ``data/manifests/{run_name}_boundaries`` with fallback to ``full_boundaries``.

    Returns the first directory containing ``lakes_boundaries.gpkg``, or ``None`` if neither
    exists.
    """
    manifests_root = Path(repo_root) / "data" / "manifests"
    cleaned = str(run_name or "").strip()

    candidates: list[Path] = []
    if cleaned:
        candidates.append(manifests_root / f"{cleaned}_boundaries")
    full_dir = manifests_root / "full_boundaries"
    if full_dir not in candidates:
        candidates.append(full_dir)

    for candidate in candidates:
        if (candidate / "lakes_boundaries.gpkg").is_file():
            return candidate
    return None


@functools.lru_cache(maxsize=16)
def _load_boundaries_bundle(
    gpkg_path_str: str,
    gpkg_mtime_ns: int,
    csv_path_str: str,
    csv_mtime_ns: int,
) -> tuple[dict[str, BaseGeometry], dict[str, BaseGeometry], dict[str, dict[str, Any]]]:
    """Read and cache GeoPackage boundary layers and locked grid table keyed by path + mtime."""
    # Unused mtime args are intentional cache-invalidation keys.
    _ = (gpkg_mtime_ns, csv_mtime_ns)

    gpkg_path = Path(gpkg_path_str)
    csv_path = Path(csv_path_str)

    grid_df = pd.read_csv(csv_path)
    grid_by_id: dict[str, dict[str, Any]] = {}
    for _, row in grid_df.iterrows():
        lid = str(row["lake_id"])
        grid_by_id[lid] = row.to_dict()

    core_gdf = gpd.read_file(gpkg_path, layer="core_lake")
    buf_gdf = gpd.read_file(gpkg_path, layer="buffered_roi")

    if core_gdf.crs is not None and core_gdf.crs.to_string() != DEFAULT_UTM_CRS:
        core_gdf = core_gdf.to_crs(DEFAULT_UTM_CRS)
    if buf_gdf.crs is not None and buf_gdf.crs.to_string() != DEFAULT_UTM_CRS:
        buf_gdf = buf_gdf.to_crs(DEFAULT_UTM_CRS)

    core_by_id = {
        str(lid): geom for lid, geom in zip(core_gdf["lake_id"], core_gdf.geometry)
    }
    buf_by_id = {
        str(lid): geom for lid, geom in zip(buf_gdf["lake_id"], buf_gdf.geometry)
    }
    return core_by_id, buf_by_id, grid_by_id


def load_lake_geometries(
    boundaries_dir: str | Path,
    lake_id: str,
) -> tuple[BaseGeometry, BaseGeometry, dict[str, Any]]:
    """Load ``(core_lake_utm, buffered_roi_utm, locked_grid_row_dict)`` for ``lake_id``.

    Backed by an LRU cache keyed by resolved file path and modification time so switching
    patches in Streamlit is instantaneous.
    """
    bdir = Path(boundaries_dir)
    gpkg_path = (bdir / "lakes_boundaries.gpkg").resolve()
    csv_path = (bdir / "lakes_locked_grid.csv").resolve()

    if not gpkg_path.is_file():
        raise FileNotFoundError(f"Missing boundaries GeoPackage: {gpkg_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing locked grid CSV: {csv_path}")

    core_by_id, buf_by_id, grid_by_id = _load_boundaries_bundle(
        str(gpkg_path),
        gpkg_path.stat().st_mtime_ns,
        str(csv_path),
        csv_path.stat().st_mtime_ns,
    )

    lid = str(lake_id)
    if lid not in core_by_id:
        raise KeyError(f"Lake '{lid}' not found in core_lake layer of {gpkg_path}")
    if lid not in buf_by_id:
        raise KeyError(f"Lake '{lid}' not found in buffered_roi layer of {gpkg_path}")
    if lid not in grid_by_id:
        raise KeyError(f"Lake '{lid}' not found in locked grid CSV {csv_path}")

    return core_by_id[lid], buf_by_id[lid], dict(grid_by_id[lid])


@functools.lru_cache(maxsize=16)
def _load_reference_bundle(
    gpkg_path_str: str, gpkg_mtime_ns: int
) -> dict[str, dict[str, BaseGeometry]]:
    """Read and cache the optional comparison layers of a GeoPackage, keyed by path + mtime."""
    _ = gpkg_mtime_ns  # cache-invalidation key
    present = {str(name) for name, _geom_type in pyogrio.list_layers(gpkg_path_str)}
    bundle: dict[str, dict[str, BaseGeometry]] = {}
    for layer in REFERENCE_LAYERS:
        if layer not in present:
            continue
        gdf = gpd.read_file(gpkg_path_str, layer=layer)
        if gdf.crs is not None and gdf.crs.to_string() != DEFAULT_UTM_CRS:
            gdf = gdf.to_crs(DEFAULT_UTM_CRS)
        bundle[layer] = {str(lid): geom for lid, geom in zip(gdf["lake_id"], gdf.geometry)}
    return bundle


def load_reference_geometries(
    boundaries_dir: str | Path, lake_id: str
) -> dict[str, BaseGeometry]:
    """Return the comparison boundaries available for ``lake_id`` (``osm_lake``, ``jrc_historical``).

    Layers missing from older GeoPackages are left out rather than raising.
    """
    gpkg_path = (Path(boundaries_dir) / "lakes_boundaries.gpkg").resolve()
    if not gpkg_path.is_file():
        return {}
    bundle = _load_reference_bundle(str(gpkg_path), gpkg_path.stat().st_mtime_ns)
    return {layer: by_id[str(lake_id)] for layer, by_id in bundle.items() if str(lake_id) in by_id}


def compute_patch_utm_box(
    grid_row: Mapping[str, Any],
    row_px: int,
    col_px: int,
    patch_px: int = 64,
) -> BaseGeometry:
    """Compute exact EPSG:32644 patch bounding box (640 m x 640 m for default 64 px @ 10 m)."""
    if int(patch_px) <= 0:
        raise ValueError(f"patch_px must be positive, got {patch_px}.")
    scale_m = float(grid_row.get("scale_m", 10.0))
    if scale_m <= 0.0:
        raise ValueError(f"scale_m must be positive, got {scale_m}.")

    bbox_minx = float(grid_row["bbox_minx"])
    bbox_maxy = float(grid_row["bbox_maxy"])

    minx = bbox_minx + int(col_px) * scale_m
    maxx = minx + int(patch_px) * scale_m
    maxy = bbox_maxy - int(row_px) * scale_m
    miny = maxy - int(patch_px) * scale_m
    return shapely_box(minx, miny, maxx, maxy)


def utm_to_mercator_geom(
    geom: BaseGeometry,
    src_crs: str = DEFAULT_UTM_CRS,
    segmentize_m: float | None = 64.0,
) -> BaseGeometry:
    """Project a UTM geometry accurately to EPSG:3857 Web Mercator using Shapely 2."""
    if geom.is_empty:
        return geom
    work_geom = geom
    if segmentize_m is not None and segmentize_m > 0.0:
        work_geom = shapely.segmentize(work_geom, max_segment_length=float(segmentize_m))

    transformer = _get_transformer(src_crs, WEB_MERCATOR_CRS)

    def _transform_coords(coords: np.ndarray) -> np.ndarray:
        if coords.shape[0] == 0:
            return coords
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])

    return shapely.transform(work_geom, _transform_coords)


def mercator_to_tile_xy(mx: float, my: float, zoom: int) -> tuple[float, float]:
    """Convert EPSG:3857 coordinates ``(mx, my)`` to fractional Web Mercator tile ``(tx, ty)``."""
    n = float(1 << int(zoom))
    span = 2.0 * WEB_MERCATOR_HALF_WORLD
    tx = ((float(mx) + WEB_MERCATOR_HALF_WORLD) / span) * n
    ty = ((WEB_MERCATOR_HALF_WORLD - float(my)) / span) * n
    return tx, ty


def tile_xy_to_mercator(tx: float, ty: float, zoom: int) -> tuple[float, float]:
    """Convert fractional Web Mercator tile ``(tx, ty)`` back to EPSG:3857 ``(mx, my)``."""
    n = float(1 << int(zoom))
    span = 2.0 * WEB_MERCATOR_HALF_WORLD
    mx = (float(tx) / n) * span - WEB_MERCATOR_HALF_WORLD
    my = WEB_MERCATOR_HALF_WORLD - (float(ty) / n) * span
    return mx, my


def _mercator_coords_to_pixels(
    coords: Sequence[tuple[float, ...]],
    zoom: int,
    crop_gx0: float,
    crop_gy0: float,
    scale_x: float,
    scale_y: float,
) -> list[tuple[float, float]]:
    """Convert a sequence of EPSG:3857 coordinates into output panel pixel ``(px, py)`` points."""
    n_px = float((1 << int(zoom)) * TILE_SIZE_PX)
    span = 2.0 * WEB_MERCATOR_HALF_WORLD
    half_w = WEB_MERCATOR_HALF_WORLD

    pts: list[tuple[float, float]] = []
    for coord in coords:
        mx = float(coord[0])
        my = float(coord[1])
        gx = ((mx + half_w) / span) * n_px
        gy = ((half_w - my) / span) * n_px
        px = (gx - crop_gx0) * scale_x
        py = (gy - crop_gy0) * scale_y
        pts.append((px, py))
    return pts


def geom_to_px_rings(
    geom_merc: BaseGeometry,
    zoom: int,
    crop_gx0: float,
    crop_gy0: float,
    scale_x: float,
    scale_y: float,
) -> list[list[tuple[float, float]]]:
    """Extract all exterior and interior polygon rings in output image pixel coordinates."""
    if geom_merc is None or geom_merc.is_empty:
        return []

    rings: list[list[tuple[float, float]]] = []
    gtype = geom_merc.geom_type

    if gtype == "Polygon":
        ext_pts = _mercator_coords_to_pixels(
            list(geom_merc.exterior.coords), zoom, crop_gx0, crop_gy0, scale_x, scale_y
        )
        if len(ext_pts) >= 2:
            rings.append(ext_pts)
        for interior in geom_merc.interiors:
            int_pts = _mercator_coords_to_pixels(
                list(interior.coords), zoom, crop_gx0, crop_gy0, scale_x, scale_y
            )
            if len(int_pts) >= 2:
                rings.append(int_pts)
    elif gtype in ("MultiPolygon", "GeometryCollection"):
        for sub in geom_merc.geoms:
            rings.extend(
                geom_to_px_rings(sub, zoom, crop_gx0, crop_gy0, scale_x, scale_y)
            )
    elif gtype in ("LineString", "LinearRing"):
        pts = _mercator_coords_to_pixels(
            list(geom_merc.coords), zoom, crop_gx0, crop_gy0, scale_x, scale_y
        )
        if len(pts) >= 2:
            rings.append(pts)
    elif gtype == "MultiLineString":
        for sub in geom_merc.geoms:
            pts = _mercator_coords_to_pixels(
                list(sub.coords), zoom, crop_gx0, crop_gy0, scale_x, scale_y
            )
            if len(pts) >= 2:
                rings.append(pts)

    return rings


def _parse_wayback_config(config_data: Mapping[str, Any]) -> list[tuple[date, str, str]]:
    """Parse ``waybackconfig.json`` dict into ``[(release_date, release_id, template), ...]``."""
    parsed: list[tuple[date, str, str]] = []
    for rel_id, entry in config_data.items():
        if not isinstance(entry, Mapping):
            continue
        title = str(entry.get("itemTitle", ""))
        match = _DATE_PATTERN.search(title)
        if not match:
            continue
        try:
            rel_date = date.fromisoformat(match.group(1))
        except ValueError:
            continue

        rel_id_str = str(rel_id).strip()
        template = str(entry.get("itemURL", "")).strip()
        if not template:
            template = WAYBACK_TILE_URL_TEMPLATE.format(
                release_id=rel_id_str, level="{level}", row="{row}", col="{col}"
            )
        parsed.append((rel_date, rel_id_str, template))
    return parsed


def _atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``target_path`` atomically via a thread-unique temporary file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_path = target_path.parent / tmp_name
    try:
        with tmp_path.open("wb") as fh:
            fh.write(payload)
        os.replace(tmp_path, target_path)
    except OSError:
        # On Windows, concurrent writers to the same file can raise PermissionError
        # even after another thread already wrote the valid destination file.
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if not target_path.is_file():
            raise


def _load_wayback_config_json(
    cache_dir: Path,
    timeout_s: float,
) -> dict[str, Any] | None:
    """Load Wayback config JSON from local cache or Esri S3, returning ``None`` if unavailable."""
    config_path = cache_dir / "waybackconfig.json"
    cached_data: dict[str, Any] | None = None
    is_fresh = False

    if config_path.is_file():
        try:
            raw_text = config_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and parsed:
                cached_data = parsed
                age_s = time.time() - config_path.stat().st_mtime
                is_fresh = age_s < _CONFIG_MAX_AGE_SECONDS
        except (OSError, ValueError):
            cached_data = None

    if cached_data is not None and is_fresh:
        return cached_data

    try:
        session = _get_http_session()
        resp = session.get(
            WAYBACK_CONFIG_URL,
            timeout=timeout_s,
            headers={"User-Agent": _USER_AGENT},
        )
        resp.raise_for_status()
        fetched = resp.json()
        if isinstance(fetched, dict) and fetched:
            try:
                _atomic_write_bytes(
                    config_path,
                    json.dumps(fetched, separators=(",", ":")).encode("utf-8"),
                )
            except OSError:
                pass
            return fetched
    except (requests.RequestException, ValueError):
        pass

    return cached_data


def _select_fallback_release(year: int) -> dict[str, str]:
    """Select the exact or nearest built-in offline Wayback release for ``year``."""
    if year in FALLBACK_WAYBACK_RELEASES:
        return dict(FALLBACK_WAYBACK_RELEASES[year])

    target = date(year, 2, 15)
    best_entry = min(
        FALLBACK_WAYBACK_RELEASES.values(),
        key=lambda item: (abs((date.fromisoformat(item["date"]) - target).days), item["date"]),
    )
    return dict(best_entry)


def get_wayback_releases(
    years: Sequence[int],
    cache_dir: str | Path = DEFAULT_WAYBACK_CACHE_DIR,
    timeout_s: float = 12.0,
) -> dict[int, dict[str, str]]:
    """Select the post-monsoon Wayback release closest to Feb 15 for each requested year.

    Loads and caches ``waybackconfig.json`` under ``cache_dir``. If offline or timed out,
    cleanly falls back to verified built-in releases without raising.
    """
    unique_years = sorted({int(y) for y in years})
    if not unique_years:
        return {}

    config_data = _load_wayback_config_json(Path(cache_dir), timeout_s=timeout_s)
    parsed_releases = _parse_wayback_config(config_data) if config_data else []

    selected: dict[int, dict[str, str]] = {}
    if parsed_releases:
        for yr in unique_years:
            target = date(yr, 2, 15)
            rel_date, rel_id, template = min(
                parsed_releases,
                key=lambda item: (
                    abs((item[0] - target).days),
                    item[0].isoformat(),
                    item[1],
                ),
            )
            selected[yr] = {
                "date": rel_date.isoformat(),
                "id": rel_id,
                "template": template,
            }
    else:
        for yr in unique_years:
            selected[yr] = _select_fallback_release(yr)

    return selected


def _make_unavailable_tile() -> Image.Image:
    """Create a dark 256x256 placeholder tile when a network tile fetch fails."""
    img = Image.new("RGB", (TILE_SIZE_PX, TILE_SIZE_PX), (28, 34, 46))
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        [(0, 0), (TILE_SIZE_PX - 1, TILE_SIZE_PX - 1)],
        outline=(51, 65, 85),
        width=1,
    )
    font = _load_font(14)
    label = "Tile unavailable"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(
        ((TILE_SIZE_PX - tw) / 2.0, (TILE_SIZE_PX - th) / 2.0),
        label,
        fill=(148, 163, 184),
        font=font,
    )
    return img


def _format_tile_url(
    template: str,
    release_id: str,
    zoom: int,
    tile_x: int,
    tile_y: int,
) -> str:
    """Format an Esri WMTS tile URL (level=z, row=y, col=x)."""
    return template.format(
        release_id=release_id,
        level=zoom,
        row=tile_y,
        col=tile_x,
    )


def _read_cached_tile(tile_path: Path) -> Image.Image | None:
    """Read and decode a cached JPEG tile from disk, returning ``None`` on miss or corruption."""
    if not tile_path.is_file():
        return None
    try:
        with Image.open(tile_path) as img:
            return img.convert("RGB")
    except Exception:
        return None


def _fetch_and_cache_tile(
    *,
    release_id: str,
    template: str,
    zoom: int,
    tile_x: int,
    tile_y: int,
    cache_dir: Path,
    timeout_s: float,
) -> tuple[Image.Image | None, str]:
    """Fetch a single tile (using disk cache if valid) -> ``(image_or_None, status)``.

    ``status`` is one of ``"cached"``, ``"fetched"``, or ``"failed"``.
    """
    tile_path = cache_dir / str(release_id) / str(zoom) / f"{tile_x}_{tile_y}.jpg"
    cached = _read_cached_tile(tile_path)
    if cached is not None:
        return cached, "cached"

    url = _format_tile_url(template, str(release_id), zoom, tile_x, tile_y)
    try:
        session = _get_http_session()
        resp = session.get(
            url,
            timeout=timeout_s,
            headers={"User-Agent": _USER_AGENT},
        )
        resp.raise_for_status()
        raw_bytes = resp.content
        if not raw_bytes:
            return None, "failed"
        with Image.open(io.BytesIO(raw_bytes)) as decoded:
            tile_img = decoded.convert("RGB")
        try:
            _atomic_write_bytes(tile_path, raw_bytes)
        except OSError:
            pass
        return tile_img, "fetched"
    except Exception:
        return None, "failed"


def _merc_bounds_tile_window(
    merc_bounds: tuple[float, float, float, float],
    zoom: int,
) -> tuple[int, int, int, int, float, float, float, float]:
    """Compute integer tile range and exact global pixel bounds for ``merc_bounds`` at ``zoom``."""
    minx, miny, maxx, maxy = merc_bounds
    tx0_f, ty0_f = mercator_to_tile_xy(minx, maxy, zoom)
    tx1_f, ty1_f = mercator_to_tile_xy(maxx, miny, zoom)

    max_tile = (1 << int(zoom)) - 1
    tx_min = max(0, min(max_tile, int(math.floor(tx0_f))))
    tx_max = max(tx_min, min(max_tile, int(math.floor(tx1_f - 1e-9))))
    ty_min = max(0, min(max_tile, int(math.floor(ty0_f))))
    ty_max = max(ty_min, min(max_tile, int(math.floor(ty1_f - 1e-9))))

    gx0 = tx0_f * TILE_SIZE_PX
    gy0 = ty0_f * TILE_SIZE_PX
    gx1 = tx1_f * TILE_SIZE_PX
    gy1 = ty1_f * TILE_SIZE_PX
    return tx_min, ty_min, tx_max, ty_max, gx0, gy0, gx1, gy1


def _pick_overview_zoom(merc_bounds: tuple[float, float, float, float]) -> int:
    """Auto-pick overview zoom: 16 if <= 36 tiles, else 15 if <= 36 tiles, else 14."""
    for candidate_z in (16, 15, 14):
        tx_min, ty_min, tx_max, ty_max, *_ = _merc_bounds_tile_window(
            merc_bounds, candidate_z
        )
        tile_count = (tx_max - tx_min + 1) * (ty_max - ty_min + 1)
        if tile_count <= _OVERVIEW_MAX_TILES:
            return candidate_z
    return 14


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    points: Sequence[tuple[float, float]],
    color: tuple[int, int, int],
    width: int,
    dash_len: float = 10.0,
    gap_len: float = 6.0,
) -> None:
    """Draw a crisp dashed polyline along ``points`` in pixel space."""
    if len(points) < 2:
        return

    period = dash_len + gap_len
    phase = 0.0

    for idx in range(len(points) - 1):
        x0, y0 = points[idx]
        x1, y1 = points[idx + 1]
        dx = x1 - x0
        dy = y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len <= 1e-6:
            continue

        ux = dx / seg_len
        uy = dy / seg_len
        pos = 0.0
        while pos < seg_len:
            in_period = phase % period
            if in_period < dash_len:
                step = min(dash_len - in_period, seg_len - pos)
                sx = x0 + ux * pos
                sy = y0 + uy * pos
                ex = x0 + ux * (pos + step)
                ey = y0 + uy * (pos + step)
                draw.line([(sx, sy), (ex, ey)], fill=color, width=width)
            else:
                step = min(period - in_period, seg_len - pos)
            pos += step
            phase += step


def _draw_geometry_overlay(
    draw: ImageDraw.ImageDraw,
    rings: Sequence[Sequence[tuple[float, float]]],
    color: tuple[int, int, int],
    width: int,
    dashed: bool = False,
    dash_len: float = 10.0,
    gap_len: float = 6.0,
) -> None:
    """Draw polygon rings either as solid or dashed polylines."""
    for ring in rings:
        if len(ring) < 2:
            continue
        if dashed:
            _draw_dashed_polyline(
                draw, ring, color=color, width=width, dash_len=dash_len, gap_len=gap_len
            )
        else:
            draw.line(list(ring), fill=color, width=width, joint="curve")


def _render_mosaic_panel(
    *,
    release: Mapping[str, str],
    zoom: int,
    merc_bounds: tuple[float, float, float, float],
    out_width: int,
    tile_lookup: Mapping[tuple[str, int, int, int], Image.Image],
    core_merc: BaseGeometry,
    buf_merc: BaseGeometry,
    patch_merc: BaseGeometry | None,
    show_overlays: bool,
    reference_merc: Mapping[str, BaseGeometry] | None = None,
) -> Image.Image:
    """Stitch cached/fetched tiles, crop to ``merc_bounds``, resize, and draw vector overlays."""
    tx_min, ty_min, tx_max, ty_max, gx0, gy0, gx1, gy1 = _merc_bounds_tile_window(
        merc_bounds, zoom
    )
    cols = tx_max - tx_min + 1
    rows = ty_max - ty_min + 1
    mosaic_w = cols * TILE_SIZE_PX
    mosaic_h = rows * TILE_SIZE_PX

    mosaic = Image.new("RGB", (mosaic_w, mosaic_h), (28, 34, 46))
    rel_id = str(release["id"])
    fallback_tile: Image.Image | None = None

    for ty in range(ty_min, ty_max + 1):
        for tx in range(tx_min, tx_max + 1):
            tile_img = tile_lookup.get((rel_id, zoom, tx, ty))
            if tile_img is None:
                if fallback_tile is None:
                    fallback_tile = _make_unavailable_tile()
                tile_img = fallback_tile
            mosaic.paste(tile_img, ((tx - tx_min) * TILE_SIZE_PX, (ty - ty_min) * TILE_SIZE_PX))

    ix0 = max(0, min(mosaic_w - 1, int(math.floor(gx0 - tx_min * TILE_SIZE_PX))))
    iy0 = max(0, min(mosaic_h - 1, int(math.floor(gy0 - ty_min * TILE_SIZE_PX))))
    ix1 = max(ix0 + 1, min(mosaic_w, int(math.ceil(gx1 - tx_min * TILE_SIZE_PX))))
    iy1 = max(iy0 + 1, min(mosaic_h, int(math.ceil(gy1 - ty_min * TILE_SIZE_PX))))

    cropped = mosaic.crop((ix0, iy0, ix1, iy1))
    crop_w = ix1 - ix0
    crop_h = iy1 - iy0
    out_h = max(1, int(round(out_width * (crop_h / crop_w))))
    panel = cropped.resize((out_width, out_h), Image.Resampling.LANCZOS)

    if show_overlays:
        crop_gx0 = float(tx_min * TILE_SIZE_PX + ix0)
        crop_gy0 = float(ty_min * TILE_SIZE_PX + iy0)
        scale_x = float(out_width) / float(crop_w)
        scale_y = float(out_h) / float(crop_h)

        draw = ImageDraw.Draw(panel)
        buf_rings = geom_to_px_rings(buf_merc, zoom, crop_gx0, crop_gy0, scale_x, scale_y)
        core_rings = geom_to_px_rings(core_merc, zoom, crop_gx0, crop_gy0, scale_x, scale_y)
        patch_rings = geom_to_px_rings(patch_merc, zoom, crop_gx0, crop_gy0, scale_x, scale_y)

        # Z-order: 100 m buffer (bottom) -> references -> core_lake -> 640x640 m patch box (top)
        _draw_geometry_overlay(
            draw,
            buf_rings,
            color=_COLOR_BUFFERED_ROI,
            width=_WIDTH_BUFFERED_ROI,
            dashed=True,
            dash_len=9.0,
            gap_len=5.0,
        )
        for layer, geom in (reference_merc or {}).items():
            _, color, dashed = _REFERENCE_STYLES[layer]
            _draw_geometry_overlay(
                draw,
                geom_to_px_rings(geom, zoom, crop_gx0, crop_gy0, scale_x, scale_y),
                color=color,
                width=2,
                dashed=dashed,
                dash_len=6.0,
                gap_len=4.0,
            )
        _draw_geometry_overlay(
            draw,
            core_rings,
            color=_COLOR_CORE_LAKE,
            width=_WIDTH_CORE_LAKE,
            dashed=False,
        )
        _draw_geometry_overlay(
            draw,
            patch_rings,
            color=_COLOR_PATCH_BOX,
            width=_WIDTH_PATCH_BOX,
            dashed=True,
            dash_len=12.0,
            gap_len=6.0,
        )

    return panel


def _draw_legend_bar(
    draw: ImageDraw.ImageDraw,
    y_top: int,
    total_w: int,
    footer_h: int,
    show_overlays: bool,
    zoom: int,
    reference_layers: Sequence[str] = (),
) -> None:
    """Draw the crisp bottom legend bar with line swatches matching rendered overlays."""
    draw.rectangle([(0, y_top), (total_w, y_top + footer_h)], fill=_BG_BAR)
    font = _load_font(12)
    row_h = footer_h - (_LEGEND_ROW_H if show_overlays and reference_layers else 0)
    cy = y_top + row_h // 2
    ty = y_top + (row_h - 14) // 2

    if not show_overlays:
        draw.text(
            (14, ty),
            f"Overlays hidden  |  Esri World Imagery Wayback (zoom z{zoom})",
            fill=_TEXT_MUTED,
            font=font,
        )
        return

    x = 14
    # Cyan solid swatch
    draw.line([(x, cy), (x + 24, cy)], fill=_COLOR_CORE_LAKE, width=2)
    x += 30
    lbl1 = "core_lake (refined 10 m)"
    draw.text((x, ty), lbl1, fill=_TEXT_SECONDARY, font=font)
    x += int(draw.textlength(lbl1, font=font)) + 20

    # Orange dashed swatch
    _draw_dashed_polyline(
        draw, [(x, cy), (x + 26, cy)], color=_COLOR_BUFFERED_ROI, width=2, dash_len=7.0, gap_len=4.0
    )
    x += 32
    lbl2 = "100 m shoreline buffer"
    draw.text((x, ty), lbl2, fill=_TEXT_SECONDARY, font=font)
    x += int(draw.textlength(lbl2, font=font)) + 20

    # Yellow dashed swatch
    _draw_dashed_polyline(
        draw, [(x, cy), (x + 28, cy)], color=_COLOR_PATCH_BOX, width=3, dash_len=8.0, gap_len=4.0
    )
    x += 34
    lbl3 = f"640x640 m patch box   |   Esri Wayback (z{zoom})"
    draw.text((x, ty), lbl3, fill=_TEXT_SECONDARY, font=font)

    # Comparison layers go on a second row so the bar also fits the narrow overview panel.
    x = 14
    ty += _LEGEND_ROW_H
    cy += _LEGEND_ROW_H
    for layer in reference_layers:
        label, color, dashed = _REFERENCE_STYLES[layer]
        _draw_geometry_overlay(
            draw, [[(x, cy), (x + 24, cy)]], color=color, width=2, dashed=dashed, dash_len=6.0, gap_len=4.0
        )
        x += 30
        draw.text((x, ty), label, fill=_TEXT_SECONDARY, font=font)
        x += int(draw.textlength(label, font=font)) + 20


def render_highres_strip(
    candidate_row: Mapping[str, Any],
    boundaries_dir: str | Path,
    *,
    view_mode: str = "tight",
    show_overlays: bool = True,
    high_detail: bool = False,
    reference_layers: Sequence[str] = (),
    show_patch_box: bool = True,
    cache_dir: str | Path = DEFAULT_WAYBACK_CACHE_DIR,
    timeout_s: float = 12.0,
) -> tuple[bytes, dict[str, Any]]:
    """Render high-res historical Esri World Imagery Wayback strip PNG + metadata dict.

    Modes:
    - ``"tight"``: 3 panels (t1 | t2 | t3), z16 default (z17 if ``high_detail``), patch + 150 m.
    - ``"context"``: 3 panels (t1 | t2 | t3), z15 default (z16 if ``high_detail``), patch + 350 m.
    - ``"overview"``: 1 whole-lake panel (t3), buffered_roi + 150 m, auto z16/z15/z14, 760 px wide.

    The cyan outline is always the refined 10 m ``core_lake``. ``reference_layers`` adds
    ``osm_lake`` and/or ``jrc_historical`` for comparison; layers absent from the GeoPackage are
    skipped.
    """
    unknown = set(reference_layers) - set(REFERENCE_LAYERS)
    if unknown:
        raise ValueError(f"Unknown reference_layers {sorted(unknown)}; expected {REFERENCE_LAYERS}.")
    if view_mode not in VALID_VIEW_MODES:
        raise ValueError(
            f"Invalid view_mode {view_mode!r}; expected one of {VALID_VIEW_MODES}."
        )

    lake_id = str(candidate_row["lake_id"])
    row_px = int(candidate_row["row_px"])
    col_px = int(candidate_row["col_px"])
    t1_year = int(candidate_row["t1_year"])
    t2_year = int(candidate_row["t2_year"])
    t3_year = int(candidate_row["t3_year"])

    core_utm, buf_utm, grid_row = load_lake_geometries(boundaries_dir, lake_id)
    patch_utm = compute_patch_utm_box(grid_row, row_px=row_px, col_px=col_px, patch_px=64)
    src_crs = str(grid_row.get("crs") or DEFAULT_UTM_CRS)

    lake_name = str(candidate_row.get("lake_name") or grid_row.get("name") or lake_id)
    split = str(candidate_row.get("split") or grid_row.get("split") or "")

    # Project lake & patch geometries accurately to EPSG:3857
    core_merc = utm_to_mercator_geom(core_utm, src_crs=src_crs, segmentize_m=50.0)
    buf_merc = utm_to_mercator_geom(buf_utm, src_crs=src_crs, segmentize_m=50.0)
    patch_merc = (
        utm_to_mercator_geom(patch_utm, src_crs=src_crs, segmentize_m=64.0) if show_patch_box else None
    )
    available = load_reference_geometries(boundaries_dir, lake_id) if reference_layers else {}
    reference_merc = {
        layer: utm_to_mercator_geom(available[layer], src_crs=src_crs, segmentize_m=50.0)
        for layer in REFERENCE_LAYERS
        if layer in reference_layers and layer in available
    }

    if view_mode == "tight":
        years = [t1_year, t2_year, t3_year]
        panel_roles = ("t1 (before)", "t2 (after)", "t3 (check persistence)")
        p_minx, p_miny, p_maxx, p_maxy = patch_utm.bounds
        crop_utm = shapely_box(p_minx - 150.0, p_miny - 150.0, p_maxx + 150.0, p_maxy + 150.0)
        merc_bounds = utm_to_mercator_geom(crop_utm, src_crs=src_crs, segmentize_m=64.0).bounds
        zoom = 17 if high_detail else 16
        panel_w = 420
        mode_label = "Tight Patch (+150 m)"
    elif view_mode == "context":
        years = [t1_year, t2_year, t3_year]
        panel_roles = ("t1 (before)", "t2 (after)", "t3 (check persistence)")
        p_minx, p_miny, p_maxx, p_maxy = patch_utm.bounds
        crop_utm = shapely_box(p_minx - 350.0, p_miny - 350.0, p_maxx + 350.0, p_maxy + 350.0)
        merc_bounds = utm_to_mercator_geom(crop_utm, src_crs=src_crs, segmentize_m=64.0).bounds
        zoom = 16 if high_detail else 15
        panel_w = 420
        mode_label = "Wider Context (+350 m)"
    else:  # "overview"
        years = [t3_year]
        panel_roles = ("Whole Lake Overview (t3)",)
        b_minx, b_miny, b_maxx, b_maxy = buf_utm.bounds
        crop_utm = shapely_box(b_minx - 150.0, b_miny - 150.0, b_maxx + 150.0, b_maxy + 150.0)
        merc_bounds = utm_to_mercator_geom(crop_utm, src_crs=src_crs, segmentize_m=64.0).bounds
        zoom = _pick_overview_zoom(merc_bounds)
        panel_w = 760
        mode_label = "Whole Lake Overview (+150 m)"

    cache_path = Path(cache_dir)
    releases = get_wayback_releases(years, cache_dir=cache_path, timeout_s=timeout_s)

    tx_min, ty_min, tx_max, ty_max, *_ = _merc_bounds_tile_window(merc_bounds, zoom)

    # Deduplicate tile fetch keys across panels, while counting per-panel slots cleanly
    panel_tile_slots: list[tuple[str, int, int, int]] = []
    unique_jobs: dict[tuple[str, int, int, int], str] = {}
    for yr in years:
        rel = releases[yr]
        rel_id = str(rel["id"])
        template = str(rel["template"])
        for ty in range(ty_min, ty_max + 1):
            for tx in range(tx_min, tx_max + 1):
                key = (rel_id, zoom, tx, ty)
                panel_tile_slots.append(key)
                unique_jobs.setdefault(key, template)

    tile_lookup: dict[tuple[str, int, int, int], Image.Image] = {}
    tile_status: dict[tuple[str, int, int, int], str] = {}

    if unique_jobs:
        workers = min(_MAX_FETCH_WORKERS, len(unique_jobs))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _fetch_and_cache_tile,
                    release_id=key[0],
                    template=template,
                    zoom=key[1],
                    tile_x=key[2],
                    tile_y=key[3],
                    cache_dir=cache_path,
                    timeout_s=timeout_s,
                ): key
                for key, template in unique_jobs.items()
            }
            for fut in as_completed(futures):
                key = futures[fut]
                try:
                    img, status = fut.result()
                except Exception:
                    img, status = None, "failed"
                tile_status[key] = status
                if img is not None:
                    tile_lookup[key] = img

    tiles_total = len(panel_tile_slots)
    tiles_cached = sum(1 for key in panel_tile_slots if tile_status.get(key) == "cached")
    tiles_fetched = sum(1 for key in panel_tile_slots if tile_status.get(key) == "fetched")
    failed_tiles = sum(1 for key in panel_tile_slots if tile_status.get(key) == "failed")

    rendered_panels: list[tuple[Image.Image, str]] = []
    for yr, role in zip(years, panel_roles):
        rel = releases[yr]
        panel_img = _render_mosaic_panel(
            release=rel,
            zoom=zoom,
            merc_bounds=merc_bounds,
            out_width=panel_w,
            tile_lookup=tile_lookup,
            core_merc=core_merc,
            buf_merc=buf_merc,
            patch_merc=patch_merc,
            show_overlays=show_overlays,
            reference_merc=reference_merc,
        )
        panel_title = f"{role}: {yr}  |  Wayback {rel['date']}"
        rendered_panels.append((panel_img, panel_title))

    pad = 12
    header_h = 36
    label_h = 24
    footer_h = 30 + (_LEGEND_ROW_H if show_overlays and reference_merc else 0)
    n_panels = len(rendered_panels)
    panel_h = max(p.height for p, _ in rendered_panels)

    total_w = n_panels * panel_w + (n_panels + 1) * pad
    total_h = header_h + label_h + panel_h + pad + footer_h

    canvas = Image.new("RGB", (total_w, total_h), _BG_CANVAS)
    draw = ImageDraw.Draw(canvas)
    font_header = _load_font(15)
    font_label = _load_font(12)

    # Top header bar
    draw.rectangle([(0, 0), (total_w, header_h)], fill=_BG_BAR)
    split_tag = f" ({split})" if split else ""
    date_summary = " / ".join(f"{yr}:{releases[yr]['date']}" for yr in years)
    header_text = (
        f"{lake_name}{split_tag}  |  {mode_label}  |  "
        f"Esri Wayback ({date_summary})"
    )
    draw.text((pad, 9), header_text, fill=_TEXT_PRIMARY, font=font_header)

    y_label = header_h + 5
    y_panel = header_h + label_h
    for idx, (panel_img, title) in enumerate(rendered_panels):
        x0 = pad + idx * (panel_w + pad)
        draw.text((x0, y_label), title, fill=_TEXT_SECONDARY, font=font_label)
        canvas.paste(panel_img, (x0, y_panel))
        draw.rectangle(
            [(x0 - 1, y_panel - 1), (x0 + panel_img.width, y_panel + panel_img.height)],
            outline=_BORDER_COLOR,
            width=1,
        )

    _draw_legend_bar(
        draw=draw,
        y_top=total_h - footer_h,
        total_w=total_w,
        footer_h=footer_h,
        show_overlays=show_overlays,
        zoom=zoom,
        reference_layers=tuple(reference_merc),
    )

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()

    meta: dict[str, Any] = {
        "view_mode": view_mode,
        "years": years,
        "release_dates": {yr: releases[yr]["date"] for yr in years},
        "zoom": zoom,
        "high_detail": bool(high_detail),
        "tiles_total": tiles_total,
        "tiles_cached": tiles_cached,
        "tiles_fetched": tiles_fetched,
        "failed_tiles": failed_tiles,
        "show_overlays": bool(show_overlays),
        "reference_layers": list(reference_merc),
    }
    return png_bytes, meta


def prefetch_highres_patches(
    candidate_rows: Sequence[Mapping[str, Any]],
    boundaries_dir: str | Path,
    *,
    view_mode: str = "tight",
    show_overlays: bool = True,
    high_detail: bool = False,
    cache_dir: str | Path = DEFAULT_WAYBACK_CACHE_DIR,
    timeout_s: float = 12.0,
) -> threading.Thread | None:
    """Warm disk tile cache for up to the next 3 candidate rows on a daemon thread.

    Deduplicates concurrent prefetches by ``(pair_id, view_mode, high_detail)`` so rapid
    Streamlit reruns never launch redundant downloads.
    """
    rows_to_warm: list[tuple[tuple[str, str, bool], dict[str, Any]]] = []
    with _PREFETCH_LOCK:
        for row in list(candidate_rows)[:3]:
            row_dict = dict(row)
            pair_id = str(row_dict.get("pair_id", "")).strip()
            if not pair_id:
                continue
            key = (pair_id, str(view_mode), bool(high_detail))
            if key in _PREFETCH_IN_FLIGHT:
                continue
            _PREFETCH_IN_FLIGHT.add(key)
            rows_to_warm.append((key, row_dict))

    if not rows_to_warm:
        return None

    def _worker() -> None:
        for key, row_dict in rows_to_warm:
            try:
                render_highres_strip(
                    row_dict,
                    boundaries_dir,
                    view_mode=view_mode,
                    show_overlays=show_overlays,
                    high_detail=high_detail,
                    cache_dir=cache_dir,
                    timeout_s=timeout_s,
                )
            except Exception:
                pass
            finally:
                with _PREFETCH_LOCK:
                    _PREFETCH_IN_FLIGHT.discard(key)

    thread = threading.Thread(
        target=_worker,
        name=f"wayback-prefetch-{view_mode}",
        daemon=True,
    )
    thread.start()
    return thread


def _compute_nir_stretch_bounds(s2_list: Sequence[np.ndarray]) -> tuple[float, float]:
    """Compute shared 2%-98% stretch bounds for False-Color NIR (B8, B4, B3)."""
    samples: list[np.ndarray] = []
    for s2 in s2_list:
        fcc = s2[[3, 2, 1], :, :]
        finite = fcc[np.isfinite(fcc)]
        if finite.size > 0:
            samples.append(finite)

    if not samples:
        return 0.02, 0.38

    all_vals = np.concatenate(samples)
    if all_vals.size < 32:
        return 0.02, 0.38

    p2, p98 = np.percentile(all_vals, [2, 98])
    lo = float(np.clip(p2, 0.0, 0.06))
    hi = float(np.clip(p98, 0.25, 0.45))
    if hi <= lo + 0.05:
        return 0.02, 0.38
    return lo, hi


def _s2_to_false_color_nir_uint8(s2: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Convert (7, H, W) S2 reflectance to (H, W, 3) False-Color NIR (R=B8, G=B4, B=B3)."""
    # Band order: [B2=0, B3=1, B4=2, B8=3, B8A=4, B11=5, B12=6]
    fcc = np.transpose(s2[[3, 2, 1], :, :], (1, 2, 0)).astype(np.float32, copy=False)
    valid = np.all(np.isfinite(fcc), axis=-1)
    scaled = (fcc - lo) / max(hi - lo, 1e-6)
    scaled = np.clip(np.where(np.isfinite(scaled), scaled, 0.0), 0.0, 1.0)
    out = (scaled * 255.0).round().astype(np.uint8)
    out[~valid] = (30, 30, 30)
    return out


def _ndwi_diff_to_rgb_uint8(ndwi_t1: np.ndarray, ndwi_t2: np.ndarray) -> np.ndarray:
    """Render NDWI diff (t2 - t1) as red=water loss, white=0, blue=water gain."""
    diff = ndwi_t2 - ndwi_t1
    valid = np.isfinite(diff)
    v = np.clip(np.where(valid, diff / 0.50, 0.0), -1.0, 1.0)

    rgb = np.full((*diff.shape, 3), 255.0, dtype=np.float32)

    neg = v < 0.0
    if np.any(neg):
        t = -v[neg]
        rgb[neg, 0] = 255.0 - 40.0 * t
        rgb[neg, 1] = 255.0 * (1.0 - t) + 25.0 * t
        rgb[neg, 2] = 255.0 * (1.0 - t) + 28.0 * t

    pos = v > 0.0
    if np.any(pos):
        t = v[pos]
        rgb[pos, 0] = 255.0 * (1.0 - t) + 33.0 * t
        rgb[pos, 1] = 255.0 * (1.0 - t) + 102.0 * t
        rgb[pos, 2] = 255.0 * (1.0 - t) + 172.0 * t

    out = np.clip(rgb, 0.0, 255.0).round().astype(np.uint8)
    out[~valid] = (128, 128, 128)
    return out


def _upscale_nearest(arr: np.ndarray, scale: int) -> np.ndarray:
    """Integer nearest-neighbor upscale preserving sharp 10 m Sentinel-2 pixels."""
    return np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)


def _overlay_core_outline(
    panel_rgb: np.ndarray,
    core_mask_small: np.ndarray,
    scale: int,
    color: tuple[int, int, int] = _COLOR_CORE_LAKE,
) -> np.ndarray:
    """Draw a crisp 2 px cyan outline of ``core_lake`` onto an upscaled Sentinel-2 panel."""
    out = panel_rgb.copy()
    core_up = _upscale_nearest(core_mask_small.astype(bool), scale)
    edge = core_up & (
        ~np.pad(core_up[:-1, :], ((1, 0), (0, 0)), constant_values=True)
        | ~np.pad(core_up[1:, :], ((0, 1), (0, 0)), constant_values=True)
        | ~np.pad(core_up[:, :-1], ((0, 0), (1, 0)), constant_values=True)
        | ~np.pad(core_up[:, 1:], ((0, 0), (0, 1)), constant_values=True)
    )
    edge2 = (
        edge
        | np.pad(edge[:-1, :], ((1, 0), (0, 0)), constant_values=False)
        | np.pad(edge[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    )
    out[edge2] = color
    return out


def render_sentinel2_false_color_strip(
    array_path: str | Path,
    candidate_row: Mapping[str, Any],
    repo_root: Path = REPO_ROOT,
) -> bytes | None:
    """Render 3-panel Sentinel-2 False-Color NIR (B8-B4-B3) + NDWI diff PNG from local ``.npz``.

    Returns ``None`` cleanly without raising if ``array_path`` does not exist locally
    (e.g., on a previews-only bundle).
    """
    if array_path is None:
        return None
    if isinstance(array_path, float) and math.isnan(array_path):
        return None

    raw_str = str(array_path).strip()
    if not raw_str:
        return None

    candidate_path = Path(raw_str)
    resolved: Path | None = None
    if candidate_path.is_file():
        resolved = candidate_path
    elif not candidate_path.is_absolute():
        rel_path = Path(repo_root) / candidate_path
        if rel_path.is_file():
            resolved = rel_path

    if resolved is None:
        return None

    with np.load(resolved) as data:
        t1_s2 = data["t1_s2"]
        t2_s2 = data["t2_s2"]
        t1_indices = data["t1_indices"]
        t2_indices = data["t2_indices"]
        lake_mask = data["lake_mask"]

    scale = 4
    patch_h, patch_w = lake_mask.shape
    panel_h, panel_w = patch_h * scale, patch_w * scale
    core_mask = lake_mask == 1

    lo, hi = _compute_nir_stretch_bounds([t1_s2, t2_s2])
    p1 = _upscale_nearest(_s2_to_false_color_nir_uint8(t1_s2, lo, hi), scale)
    p1 = _overlay_core_outline(p1, core_mask, scale, color=_COLOR_CORE_LAKE)

    p2 = _upscale_nearest(_s2_to_false_color_nir_uint8(t2_s2, lo, hi), scale)
    p2 = _overlay_core_outline(p2, core_mask, scale, color=_COLOR_CORE_LAKE)

    p3 = _upscale_nearest(_ndwi_diff_to_rgb_uint8(t1_indices[0], t2_indices[0]), scale)
    p3 = _overlay_core_outline(p3, core_mask, scale, color=(0, 175, 200))

    lake_name = str(candidate_row.get("lake_name") or candidate_row.get("lake_id") or "Patch")
    t1_year = candidate_row.get("t1_year", "t1")
    t2_year = candidate_row.get("t2_year", "t2")
    split = str(candidate_row.get("split") or "")
    split_tag = f" ({split})" if split else ""

    pad = 12
    header_h = 34
    label_h = 22
    footer_h = 28

    total_w = 3 * panel_w + 4 * pad
    total_h = header_h + label_h + panel_h + pad + footer_h

    canvas = Image.new("RGB", (total_w, total_h), _BG_CANVAS)
    draw = ImageDraw.Draw(canvas)
    font_header = _load_font(15)
    font_label = _load_font(12)
    font_footer = _load_font(11)

    draw.rectangle([(0, 0), (total_w, header_h)], fill=_BG_BAR)
    header_text = (
        f"{lake_name}{split_tag}  |  Sentinel-2 10 m False-Color NIR (B8-B4-B3)  |  "
        f"{t1_year} -> {t2_year}"
    )
    draw.text((pad, 8), header_text, fill=_TEXT_PRIMARY, font=font_header)

    panels = [
        (p1, f"t1 ({t1_year}) False-Color NIR (B8-B4-B3)"),
        (p2, f"t2 ({t2_year}) False-Color NIR (B8-B4-B3)"),
        (p3, f"NDWI Diff ({t2_year} - {t1_year}): Red- / Blue+"),
    ]

    y_label = header_h + 4
    y_panel = header_h + label_h
    for idx, (arr, title) in enumerate(panels):
        x0 = pad + idx * (panel_w + pad)
        draw.text((x0, y_label), title, fill=_TEXT_SECONDARY, font=font_label)
        canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, y_panel))
        draw.rectangle(
            [(x0 - 1, y_panel - 1), (x0 + panel_w, y_panel + panel_h)],
            outline=_BORDER_COLOR,
            width=1,
        )

    draw.rectangle([(0, total_h - footer_h), (total_w, total_h)], fill=_BG_BAR)
    footer_text = (
        "Bright Crimson = Weeds / Vegetation (high NIR)  |  "
        "Pitch Black = Open Water  |  Cyan Outline = core_lake"
    )
    draw.text((pad, total_h - footer_h + 7), footer_text, fill=_TEXT_MUTED, font=font_footer)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
