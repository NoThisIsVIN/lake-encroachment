"""Stage 1: Build refined 10 m lake boundaries and locked 10 m UTM grids.

GeoPackage layers (all ``EPSG:32644``):
    osm_lake        smooth OpenStreetMap shoreline
    core_lake       refined 10 m lakebed (``src.data.refine_boundaries``)
    jrc_historical  30 m JRC extent, reference only, never part of ``core_lake``
    buffered_roi    100 m shoreline buffer around ``core_lake``

Refine existing boundaries from local GeoTIFFs (no Earth Engine or network needed):
    uv run python -m src.data.build_boundaries --refine-only \
        --manifest data/manifests/full_lakes.csv \
        --raw-dir data/raw/full \
        --out-dir data/manifests/full_boundaries

Build from scratch (OSM + Earth Engine). ``core_lake`` starts as the smooth ``osm_lake``; export
imagery on the locked grid, then run ``--refine-only``:
    uv run python -m src.data.build_boundaries \
        --manifest data/manifests/pilot_lakes.csv \
        --out-dir data/manifests/pilot_boundaries
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import ee
import folium
import geopandas as gpd
import osmnx as ox
import pandas as pd
import pyogrio
import requests
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from src.data.config import DEFAULT_CONFIG_PATH, haversine_km, load_config
from src.data.refine_boundaries import (
    load_lake_stacks,
    locked_box,
    polygonal,
    refine_core_geometry,
)
from src.gee_auth import initialize_ee

REQUIRED_MANIFEST_COLUMNS = {
    "lake_id",
    "name",
    "region",
    "split",
    "lat",
    "lon",
    "osm_ids",
    "search_radius_m",
    "source",
    "notes",
}

_EXCLUDED_WATER_TYPES = {
    "river",
    "canal",
    "wastewater",
    "stream",
    "ditch",
    "drain",
    "oxbow",
    "fishpond",
}

_VALID_SPLITS = {"train", "val", "test"}

# jrc_source attribute values: where a jrc_historical geometry came from.
JRC_SOURCE_GSW = "jrc_gsw_max_extent"
# Boundaries built before refinement only stored the union, so that union is what is preserved.
# Outside osm_lake it is exactly the JRC extent.
JRC_SOURCE_LEGACY = "legacy_osm_union_jrc"

_OVERPASS_MIRRORS = (
    "https://overpass.openstreetmap.fr/api",
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
)


def validate_manifest(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Validate lake manifest columns, exclusions, split hygiene, and test radius."""
    missing = REQUIRED_MANIFEST_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Manifest contains no lakes.")

    # Unique lake_id check
    dups = df["lake_id"][df["lake_id"].duplicated()].tolist()
    if dups:
        raise ValueError(f"Duplicate lake_id entries in manifest: {dups}")

    # Valid splits & zero train/test overlap (redundant with uniqueness but explicit)
    bad_splits = set(df["split"].astype(str).unique()) - _VALID_SPLITS
    if bad_splits:
        raise ValueError(f"Invalid split values: {sorted(bad_splits)}; expected {_VALID_SPLITS}.")

    train_ids = set(df.loc[df["split"] == "train", "lake_id"])
    test_ids = set(df.loc[df["split"] == "test", "lake_id"])
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"Train/test lake_id leakage detected: {sorted(overlap)}")

    geo_cfg = cfg["geography"]
    excluded = [e.strip().lower() for e in geo_cfg.get("excluded_lakes", [])]
    test_region = geo_cfg["test_region"]
    center_lat = float(geo_cfg["test_center_lat"])
    center_lon = float(geo_cfg["test_center_lon"])
    max_radius_km = float(geo_cfg["test_radius_km"])

    for _, row in df.iterrows():
        lake_id = str(row["lake_id"])
        name = str(row["name"])
        haystack = f"{lake_id} {name}".lower()
        for ex in excluded:
            # Check full phrase and primary token (e.g., 'kolleru' from 'Kolleru Lake')
            ex_tokens = [ex, ex.split()[0]] if ex else []
            if any(tok and tok in haystack for tok in ex_tokens):
                raise ValueError(
                    f"Excluded lake detected in manifest: '{name}' ({lake_id}) matches '{ex}'."
                )

        if str(row["region"]) == test_region:
            dist_km = haversine_km(float(row["lat"]), float(row["lon"]), center_lat, center_lon)
            if dist_km > max_radius_km:
                raise ValueError(
                    f"Lake '{name}' ({lake_id}) is {dist_km:.1f} km from Guntur center, "
                    f"exceeding {max_radius_km:.1f} km limit."
                )


def _parse_osm_ids(osm_ids_str: str | None) -> set[tuple[str, int]]:
    """Parse semicolon-separated 'way/123;relation/456' into {(type, id)}."""
    if osm_ids_str is None or (isinstance(osm_ids_str, float) and math.isnan(osm_ids_str)):
        return set()
    raw = str(osm_ids_str).strip()
    if not raw:
        return set()
    parsed: set[tuple[str, int]] = set()
    for token in raw.split(";"):
        tok = token.strip()
        if not tok:
            continue
        if "/" not in tok:
            raise ValueError(f"Invalid OSM ID token '{tok}'; expected '<type>/<id>'.")
        el_type, el_id = tok.split("/", 1)
        parsed.add((el_type.strip().lower(), int(el_id.strip())))
    return parsed


def fetch_osm_lake_polygon(
    lat: float,
    lon: float,
    search_radius_m: float,
    osm_ids_str: str | None,
    target_crs: str,
    min_lake_area_ha: float = 5.0,
) -> BaseGeometry:
    """Fetch and union OSM water polygon(s) in the target UTM CRS."""
    gdf = ox.features_from_point((lat, lon), tags={"natural": "water"}, dist=search_radius_m)
    if gdf.empty:
        raise ValueError(f"No OSM natural=water features found near ({lat}, {lon}).")

    polys = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    if "water" in polys.columns:
        polys = polys[~polys["water"].fillna("").astype(str).str.lower().isin(_EXCLUDED_WATER_TYPES)]

    if polys.empty:
        raise ValueError(f"No valid lake polygons left after water-type filtering near ({lat}, {lon}).")

    requested = _parse_osm_ids(osm_ids_str)
    if requested:
        matched_positions: list[int] = []
        found_keys: set[tuple[str, int]] = set()
        for pos, idx in enumerate(polys.index):
            if isinstance(idx, tuple) and len(idx) >= 2:
                key = (str(idx[0]).lower(), int(idx[1]))
            else:
                raise ValueError(f"Unexpected OSMnx index format: {idx!r}")
            if key in requested:
                matched_positions.append(pos)
                found_keys.add(key)

        missing = requested - found_keys
        if missing:
            raise ValueError(
                f"Requested OSM ID(s) not found near ({lat}, {lon}) within {search_radius_m} m: "
                f"{sorted(missing)}"
            )
        selected = polys.iloc[matched_positions].to_crs(target_crs)
    else:
        # Fallback for census entries without explicit OSM IDs
        polys_utm = polys.to_crs(target_crs)
        polys_utm["_area_ha"] = polys_utm.geometry.area / 10000.0
        pt_utm = gpd.GeoSeries([shape({"type": "Point", "coordinates": [lon, lat]})], crs="EPSG:4326").to_crs(
            target_crs
        ).iloc[0]
        containing = polys_utm[polys_utm.geometry.contains(pt_utm)]
        if not containing.empty:
            selected = containing.sort_values("_area_ha", ascending=False).iloc[[0]]
        else:
            big = polys_utm[polys_utm["_area_ha"] >= min_lake_area_ha].copy()
            if big.empty:
                raise ValueError(
                    f"No OSM lake polygon >= {min_lake_area_ha} ha found near ({lat}, {lon})."
                )
            big["_dist"] = big.geometry.distance(pt_utm)
            selected = big.sort_values("_dist").iloc[[0]]

    valid_geoms = [make_valid(g) for g in selected.geometry if g is not None and not g.is_empty]
    if not valid_geoms:
        raise ValueError(f"Selected OSM geometries are empty near ({lat}, {lon}).")
    return make_valid(unary_union(valid_geoms))


def fetch_jrc_intersecting_polygon(
    osm_geom_utm: BaseGeometry,
    cfg: dict[str, Any],
) -> BaseGeometry | None:
    """Fetch JRC GSW max_extent polygons intersecting the OSM lake (within 30 m tolerance)."""
    target_crs = cfg["imagery"]["crs"]
    search_poly_utm = make_valid(osm_geom_utm.buffer(300.0))
    search_poly_wgs = (
        gpd.GeoSeries([search_poly_utm], crs=target_crs).to_crs("EPSG:4326").iloc[0]
    )
    roi = ee.Geometry(search_poly_wgs.__geo_interface__)

    jrc_max = ee.Image(cfg["gee_collections"]["jrc_gsw"]).select("max_extent")
    vectors = jrc_max.selfMask().reduceToVectors(
        geometry=roi,
        scale=30,
        geometryType="polygon",
        eightConnected=True,
        bestEffort=True,
        maxPixels=1e8,
    )
    fc = vectors.getInfo()
    features = fc.get("features", []) if isinstance(fc, dict) else []
    if not features:
        return None

    jrc_polys_wgs = [shape(f["geometry"]) for f in features if f.get("geometry")]
    if not jrc_polys_wgs:
        return None

    jrc_gdf_utm = gpd.GeoDataFrame(geometry=jrc_polys_wgs, crs="EPSG:4326").to_crs(target_crs)
    tol_geom = osm_geom_utm.buffer(30.0)
    kept = [
        make_valid(g)
        for g in jrc_gdf_utm.geometry
        if g is not None and not g.is_empty and g.intersects(tol_geom)
    ]
    if not kept:
        return None
    return make_valid(unary_union(kept))


def lock_utm_bbox(
    geom_utm: BaseGeometry,
    scale_m: int,
    min_span_m: int,
) -> tuple[float, float, float, float]:
    """Snap UTM bounding box outward to exact scale_m multiples and >= min_span_m."""
    b_minx, b_miny, b_maxx, b_maxy = geom_utm.bounds
    minx = math.floor(b_minx / scale_m) * scale_m
    miny = math.floor(b_miny / scale_m) * scale_m
    maxx = math.ceil(b_maxx / scale_m) * scale_m
    maxy = math.ceil(b_maxy / scale_m) * scale_m

    if (maxx - minx) < min_span_m:
        deficit_px = math.ceil((min_span_m - (maxx - minx)) / scale_m)
        pad_left_px = deficit_px // 2
        pad_right_px = deficit_px - pad_left_px
        minx -= pad_left_px * scale_m
        maxx += pad_right_px * scale_m

    if (maxy - miny) < min_span_m:
        deficit_px = math.ceil((min_span_m - (maxy - miny)) / scale_m)
        pad_bot_px = deficit_px // 2
        pad_top_px = deficit_px - pad_bot_px
        miny -= pad_bot_px * scale_m
        maxy += pad_top_px * scale_m

    return (float(minx), float(miny), float(maxx), float(maxy))


def _build_folium_map(
    osm_gdf: gpd.GeoDataFrame,
    core_gdf: gpd.GeoDataFrame,
    buf_gdf: gpd.GeoDataFrame,
    bbox_gdf: gpd.GeoDataFrame,
    out_html: Path,
    jrc_gdf: gpd.GeoDataFrame | None = None,
) -> None:
    """Create interactive Folium inspection map (reprojected to EPSG:4326)."""
    osm_wgs = osm_gdf.to_crs("EPSG:4326")
    core_wgs = core_gdf.to_crs("EPSG:4326")
    buf_wgs = buf_gdf.to_crs("EPSG:4326")
    bbox_wgs = bbox_gdf.to_crs("EPSG:4326")

    bounds = bbox_wgs.total_bounds  # [minx, miny, maxx, maxy]
    center_lat = (bounds[1] + bounds[3]) / 2.0
    center_lon = (bounds[0] + bounds[2]) / 2.0

    m = folium.Map(location=[center_lat, center_lon], zoom_start=7, tiles=None, max_zoom=19)
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="CartoDB Voyager (Streets)",
        max_zoom=19,
        show=False,
    ).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Esri World Imagery (Satellite)",
        max_zoom=19,
        show=True,
    ).add_to(m)

    def _popup_html(row: pd.Series) -> folium.Popup:
        html = (
            f"<b>{row['name']}</b><br>"
            f"<code>{row['lake_id']}</code><br>"
            f"Region: {row['region']} | Split: <b>{row['split']}</b><br>"
            f"OSM area: {row['osm_area_ha']:.2f} ha<br>"
            f"JRC area: {row['jrc_area_ha']:.2f} ha<br>"
            f"Core area: {row['core_area_ha']:.2f} ha<br>"
            f"Buffered ROI: {row['buffered_area_ha']:.2f} ha<br>"
            f"Locked grid: {int(row['width_px'])}×{int(row['height_px'])} px "
            f"({row['crs']}, 10 m/px)"
        )
        return folium.Popup(html, max_width=300)

    fg_osm = folium.FeatureGroup(name="OSM polygon (pink)", show=True)
    fg_core = folium.FeatureGroup(name="Refined 10 m core lakebed (cyan)", show=True)
    fg_buf = folium.FeatureGroup(name="100 m buffered ROI (orange)", show=True)
    fg_bbox = folium.FeatureGroup(name="Locked 10 m UTM export bbox (red dashed)", show=False)

    for _, row in osm_wgs.iterrows():
        folium.GeoJson(
            row.geometry.__geo_interface__,
            style_function=lambda _: {
                "color": "#f472b6",
                "weight": 2,
                "fillColor": "#f472b6",
                "fillOpacity": 0.05,
            },
            tooltip=f"OSM: {row['name']}",
            popup=_popup_html(row),
        ).add_to(fg_osm)

    for _, row in core_wgs.iterrows():
        folium.GeoJson(
            row.geometry.__geo_interface__,
            style_function=lambda _: {
                "color": "#00e5ff",
                "weight": 2.5,
                "fillColor": "#00e5ff",
                "fillOpacity": 0.08,
            },
            tooltip=f"Core (refined 10 m): {row['name']}",
            popup=_popup_html(row),
        ).add_to(fg_core)

    for _, row in buf_wgs.iterrows():
        folium.GeoJson(
            row.geometry.__geo_interface__,
            style_function=lambda _: {
                "color": "#fb923c",
                "weight": 1.8,
                "dashArray": "5, 4",
                "fillOpacity": 0.0,
            },
            tooltip=f"100 m Buffer: {row['name']}",
            popup=_popup_html(row),
        ).add_to(fg_buf)

    for _, row in bbox_wgs.iterrows():
        folium.GeoJson(
            row.geometry.__geo_interface__,
            style_function=lambda _: {
                "color": "#ef4444",
                "weight": 2,
                "dashArray": "6, 6",
                "fillOpacity": 0.0,
            },
            tooltip=f"Locked BBox: {row['name']} ({int(row['width_px'])}x{int(row['height_px'])} px)",
            popup=_popup_html(row),
        ).add_to(fg_bbox)

    fg_bbox.add_to(m)
    if jrc_gdf is not None and not jrc_gdf.empty:
        fg_jrc = folium.FeatureGroup(name="Historical 30 m JRC reference (purple dashed)", show=True)
        for _, row in jrc_gdf.to_crs("EPSG:4326").iterrows():
            folium.GeoJson(
                row.geometry.__geo_interface__,
                style_function=lambda _: {
                    "color": "#c084fc",
                    "weight": 1.8,
                    "dashArray": "4, 4",
                    "fillOpacity": 0.0,
                },
                tooltip=f"JRC reference: {row['name']}",
            ).add_to(fg_jrc)
        fg_jrc.add_to(m)
    fg_buf.add_to(m)
    fg_osm.add_to(m)
    fg_core.add_to(m)

    # Add quick jump markers so all lakes are easy to locate across Chennai & Khammam
    for _, row in core_wgs.iterrows():
        centroid = row.geometry.centroid
        color = "blue" if row["split"] == "train" else "red"
        folium.Marker(
            location=[centroid.y, centroid.x],
            icon=folium.Icon(color=color, icon="tint", prefix="fa"),
            tooltip=f"{row['name']} ({row['split']})",
            popup=_popup_html(row),
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
    m.save(str(out_html))


def _fetch_osm_with_failover(
    lat: float,
    lon: float,
    search_radius_m: float,
    osm_ids_str: str | None,
    target_crs: str,
    min_lake_area_ha: float,
    mirrors: list[str],
) -> BaseGeometry:
    """Fetch OSM lake polygon with sticky Overpass mirror failover and backoff."""
    last_err: Exception | None = None
    for attempt in range(3):
        for idx, mirror in enumerate(list(mirrors)):
            ox.settings.overpass_url = mirror
            ox.settings.requests_timeout = 30
            try:
                geom = fetch_osm_lake_polygon(
                    lat=lat,
                    lon=lon,
                    search_radius_m=search_radius_m,
                    osm_ids_str=osm_ids_str,
                    target_crs=target_crs,
                    min_lake_area_ha=min_lake_area_ha,
                )
                if idx != 0:
                    mirrors.remove(mirror)
                    mirrors.insert(0, mirror)
                return geom
            except Exception as err:  # noqa: BLE001
                is_network = isinstance(err, requests.RequestException) or (
                    type(err).__module__.startswith("osmnx")
                )
                if isinstance(err, ValueError) and not is_network:
                    raise
                last_err = err
                print(
                    f"  [retry] Overpass mirror {mirror} failed ({type(err).__name__}: {err}); "
                    "trying next...",
                    flush=True,
                )
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"All Overpass mirrors failed near ({lat}, {lon}): {last_err}") from last_err


def _fetch_jrc_with_retry(
    osm_geom_utm: BaseGeometry,
    cfg: dict[str, Any],
    max_attempts: int = 3,
) -> BaseGeometry | None:
    """Fetch JRC GSW polygon with retry on transient Earth Engine errors."""
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fetch_jrc_intersecting_polygon(osm_geom_utm, cfg)
        except Exception as err:  # noqa: BLE001
            last_err = err
            if attempt == max_attempts:
                break
            delay = 2.0 * attempt
            print(f"  [retry {attempt}/{max_attempts - 1}] JRC fetch failed ({err}); retrying in {delay:.1f}s...")
            time.sleep(delay)
    assert last_err is not None
    raise RuntimeError(f"JRC fetch failed after {max_attempts} attempts: {last_err}") from last_err


def _write_boundary_artifacts(
    out_dir: Path,
    records: dict[str, list[dict[str, Any]]],
    csv_rows: list[dict[str, Any]],
    target_crs: str,
) -> pd.DataFrame:
    """Write GeoPackage layers, locked grid CSV, and Folium map; return the grid table."""
    gdfs = {
        layer: gpd.GeoDataFrame(rows, geometry="geometry", crs=target_crs)
        for layer, rows in records.items()
        if rows
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = out_dir / "lakes_boundaries.gpkg"
    tmp_path = out_dir / "lakes_boundaries.tmp.gpkg"
    tmp_path.unlink(missing_ok=True)
    for layer in ("osm_lake", "core_lake", "jrc_historical", "buffered_roi"):
        if layer in gdfs:
            gdfs[layer].to_file(tmp_path, layer=layer, driver="GPKG")
    tmp_path.replace(gpkg_path)

    csv_path = out_dir / "lakes_locked_grid.csv"
    grid_df = pd.DataFrame(csv_rows)
    grid_df.to_csv(csv_path, index=False)

    bbox_gdf = gpd.GeoDataFrame(
        [{**row, "geometry": locked_box(row)} for row in csv_rows], geometry="geometry", crs=target_crs
    )
    map_path = out_dir / "lakes_map.html"
    _build_folium_map(
        gdfs["osm_lake"],
        gdfs["core_lake"],
        gdfs["buffered_roi"],
        bbox_gdf,
        map_path,
        jrc_gdf=gdfs.get("jrc_historical"),
    )
    if "pilot" in out_dir.name.lower():
        shutil.copyfile(map_path, out_dir / "pilot_lakes_map.html")

    print("\n=== Stage 1 Boundary Summary ===")
    cols = [
        "lake_id",
        "split",
        "osm_area_ha",
        "jrc_area_ha",
        "core_area_ha",
        "buffered_area_ha",
        "width_px",
        "height_px",
        "approx_patches_64",
    ]
    print(grid_df[cols].to_string(index=False))
    print(f"\nSaved GeoPackage: {gpkg_path}")
    print(f"Saved Grid CSV:   {csv_path}")
    print(f"Saved Folium Map: {map_path}")
    return grid_df


def refine_existing_boundaries(
    manifest_path: Path,
    out_dir: Path,
    raw_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> pd.DataFrame:
    """Refine ``core_lake`` in an existing boundaries directory from local aligned GeoTIFFs.

    Needs no Earth Engine or network access. Locked grids are never changed: water found outside
    OSM is clipped so the shoreline buffer still fits, which keeps exported rasters aligned.
    Re-running is idempotent because the inputs (``osm_lake``, ``jrc_historical``) are preserved.
    """
    cfg = load_config(config_path)
    manifest = pd.read_csv(manifest_path)
    validate_manifest(manifest, cfg)
    target_crs = cfg["imagery"]["crs"]
    buffer_m = float(cfg["imagery"]["shoreline_buffer_m"])
    min_area_ha = float(cfg["geography"]["min_lake_area_ha"])
    years = [int(y) for y in cfg["imagery"]["default_years"]]

    gpkg_path = out_dir / "lakes_boundaries.gpkg"
    grid_df = pd.read_csv(out_dir / "lakes_locked_grid.csv")
    if set(grid_df["lake_id"]) != set(manifest["lake_id"]):
        raise ValueError("Manifest and locked grid CSV list different lakes; rebuild boundaries first.")

    layers = {str(name) for name, _ in pyogrio.list_layers(gpkg_path)}

    def _read(layer: str) -> gpd.GeoDataFrame:
        return gpd.read_file(gpkg_path, layer=layer).to_crs(target_crs).set_index("lake_id")

    osm_gdf = _read("osm_lake")
    has_jrc = "jrc_historical" in layers
    jrc_gdf = _read("jrc_historical" if has_jrc else "core_lake")

    records: dict[str, list[dict[str, Any]]] = {
        "osm_lake": [],
        "core_lake": [],
        "jrc_historical": [],
        "buffered_roi": [],
    }
    csv_rows: list[dict[str, Any]] = []
    for row in grid_df.to_dict("records"):
        lake_id = str(row["lake_id"])
        osm_geom = osm_gdf.geometry[lake_id]
        jrc_geom = jrc_gdf.geometry[lake_id] if lake_id in jrc_gdf.index else None
        stacks, transform = load_lake_stacks(raw_dir / lake_id, years, row)
        missing = sorted(set(years) - set(stacks))
        if missing:
            raise FileNotFoundError(f"Missing GeoTIFFs for {lake_id} in {raw_dir}: {missing}")

        grid_box = locked_box(row)
        # 0.5 m slack absorbs buffer discretization so the grid always covers buffered_roi.
        allowed = grid_box.buffer(-(buffer_m + 0.5), join_style="mitre")
        core_geom = refine_core_geometry(
            osm_geom,
            stacks,
            transform,
            allowed_geom=allowed,
            jrc_geom=polygonal(jrc_geom) if jrc_geom is not None else None,
        )
        buffered_geom = make_valid(core_geom.buffer(buffer_m))
        if not grid_box.covers(buffered_geom):
            raise ValueError(f"Refined buffer of {lake_id} leaves the locked grid; re-export needed.")
        if core_geom.area / 1e4 < min_area_ha:
            raise ValueError(f"Lake {lake_id} refined core is below the {min_area_ha} ha minimum.")

        meta = {
            **row,
            "core_area_ha": round(core_geom.area / 1e4, 2),
            "buffered_area_ha": round(buffered_geom.area / 1e4, 2),
        }
        records["osm_lake"].append({**meta, "geometry": osm_geom})
        records["core_lake"].append({**meta, "geometry": core_geom})
        records["buffered_roi"].append({**meta, "geometry": buffered_geom})
        if jrc_geom is not None:
            source = jrc_gdf.loc[lake_id, "jrc_source"] if has_jrc else JRC_SOURCE_LEGACY
            records["jrc_historical"].append({**meta, "jrc_source": source, "geometry": jrc_geom})
        csv_rows.append(meta)

    return _write_boundary_artifacts(out_dir, records, csv_rows, target_crs)


def build_all_boundaries(
    manifest_path: Path,
    out_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> pd.DataFrame:
    """Fetch OSM + JRC boundaries and lock the 10 m UTM grid, GPKG, CSV, and Folium map.

    ``core_lake`` is the smooth ``osm_lake`` until ``refine_existing_boundaries`` runs. The grid is
    sized from OSM and JRC together so exports already cover any historical lakebed.
    """
    ox.settings.use_cache = True
    ox.settings.overpass_rate_limit = False

    cfg = load_config(config_path)
    df = pd.read_csv(manifest_path)
    validate_manifest(df, cfg)

    project = initialize_ee()
    if project is None:
        raise RuntimeError("Earth Engine initialization failed. Resolve ADC credentials first.")

    target_crs = cfg["imagery"]["crs"]
    scale_m = int(cfg["imagery"]["scale_m"])
    buffer_m = float(cfg["imagery"]["shoreline_buffer_m"])
    patch_px = int(cfg["patches"]["size_px"])
    min_span_m = patch_px * scale_m
    min_area_ha = float(cfg["geography"]["min_lake_area_ha"])

    out_dir.mkdir(parents=True, exist_ok=True)
    mirrors = list(_OVERPASS_MIRRORS)

    records: dict[str, list[dict[str, Any]]] = {
        "osm_lake": [],
        "core_lake": [],
        "jrc_historical": [],
        "buffered_roi": [],
    }
    csv_rows: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        lake_id = str(row["lake_id"])
        name = str(row["name"])
        region = str(row["region"])
        split = str(row["split"])
        lat = float(row["lat"])
        lon = float(row["lon"])
        osm_ids = None if pd.isna(row["osm_ids"]) else str(row["osm_ids"])
        radius = float(row["search_radius_m"])

        print(f"Processing {lake_id} ({name}, {region}/{split})...", flush=True)
        osm_geom = _fetch_osm_with_failover(
            lat=lat,
            lon=lon,
            search_radius_m=radius,
            osm_ids_str=osm_ids,
            target_crs=target_crs,
            min_lake_area_ha=min_area_ha,
            mirrors=mirrors,
        )
        jrc_geom = _fetch_jrc_with_retry(osm_geom, cfg)

        parts = [osm_geom] + ([jrc_geom] if jrc_geom is not None else [])
        grid_extent = make_valid(unary_union(parts)).buffer(buffer_m)
        core_geom = osm_geom

        osm_area_ha = float(osm_geom.area / 10000.0)
        jrc_area_ha = float(jrc_geom.area / 10000.0) if jrc_geom is not None else 0.0
        core_area_ha = float(core_geom.area / 10000.0)
        if core_area_ha < min_area_ha:
            raise ValueError(
                f"Lake {lake_id} core area ({core_area_ha:.2f} ha) is below minimum {min_area_ha} ha."
            )

        buffered_geom = make_valid(core_geom.buffer(buffer_m))
        buffered_area_ha = float(buffered_geom.area / 10000.0)

        minx, miny, maxx, maxy = lock_utm_bbox(grid_extent, scale_m=scale_m, min_span_m=min_span_m)
        width_px = int(round((maxx - minx) / scale_m))
        height_px = int(round((maxy - miny) / scale_m))
        approx_patches_64 = (width_px // patch_px) * (height_px // patch_px)

        meta = {
            "lake_id": lake_id,
            "name": name,
            "region": region,
            "split": split,
            "osm_area_ha": round(osm_area_ha, 2),
            "jrc_area_ha": round(jrc_area_ha, 2),
            "core_area_ha": round(core_area_ha, 2),
            "buffered_area_ha": round(buffered_area_ha, 2),
            "bbox_minx": minx,
            "bbox_miny": miny,
            "bbox_maxx": maxx,
            "bbox_maxy": maxy,
            "width_px": width_px,
            "height_px": height_px,
            "approx_patches_64": approx_patches_64,
            "crs": target_crs,
            "scale_m": scale_m,
        }

        records["osm_lake"].append({**meta, "geometry": osm_geom})
        records["core_lake"].append({**meta, "geometry": core_geom})
        records["buffered_roi"].append({**meta, "geometry": buffered_geom})
        if jrc_geom is not None:
            records["jrc_historical"].append(
                {**meta, "jrc_source": JRC_SOURCE_GSW, "geometry": jrc_geom}
            )
        csv_rows.append(meta)

    return _write_boundary_artifacts(out_dir, records, csv_rows, target_crs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build refined 10 m lake boundaries and locked 10 m UTM grids."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to lake manifest CSV.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for artifacts.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to project_config.yaml.",
    )
    parser.add_argument(
        "--refine-only",
        action="store_true",
        help="Refine core_lake in --out-dir from local GeoTIFFs in --raw-dir (no Earth Engine).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Directory of <lake_id>/<year>.tif GeoTIFFs (required with --refine-only).",
    )
    args = parser.parse_args(argv)
    if args.refine_only:
        if args.raw_dir is None:
            parser.error("--refine-only requires --raw-dir")
        refine_existing_boundaries(
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            raw_dir=args.raw_dir,
            config_path=args.config,
        )
        return 0
    build_all_boundaries(manifest_path=args.manifest, out_dir=args.out_dir, config_path=args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
