"""Fine 10 m lakebed refinement from local Sentinel-2 + Dynamic World GeoTIFFs (no network).

``core_lake`` used to be ``osm_lake`` unioned with the 30 m Landsat ``JRC max_extent``, whose
vectorized pixels put 30 m stair-steps on top of houses, roads and trees. This module replaces
that union with a 10 m multi-year water consensus read from ``data/raw/<run>/<lake_id>/*.tif``:

1. Per year, water = ``NDWI > 0.05``, or ``dw_label == 0`` backed by ``NDWI > -0.15``, minus built
   / Open Buildings pixels. The Dynamic World water label bleeds 1-2 px over dry embankments
   (median NDWI there is about -0.4), so on its own it would push the shoreline outwards.
2. Keep pixels that are water in at least ``min_water_years`` of the available years. A single wet
   year is kept only where JRC history also saw water, since it is otherwise usually a flooded
   field. JRC acts purely as a yes/no vote per patch; its 30 m outline never enters the geometry.
3. Open by 15 m to cut ditches and canals, then keep only parts touching ``osm_lake``.
4. Union with the smooth ``osm_lake``, then remove ground that was built in *every* year and never
   water. Ground that was water and was built on later stays in: that is the encroachment signal.
5. Fill small holes and smooth with Douglas-Peucker + Chaikin in ``EPSG:32644``.

Everything here is deterministic and works on plain arrays / shapely geometries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
import shapely
from rasterio.features import shapes
from rasterio.transform import Affine, from_origin
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

_DW_WATER = 0
_DW_BUILT = 6
_B3, _B8, _DW, _OB = 1, 3, 7, 8


@dataclass(frozen=True)
class RefineParams:
    """Tunable refinement constants (metres / hectares in EPSG:32644)."""

    ndwi_threshold: float = 0.05
    dw_min_ndwi: float = -0.15
    ob_built_threshold: float = 0.35
    min_water_years: int = 2
    opening_m: float = 15.0
    closing_m: float = 5.0
    connect_tolerance_m: float = 15.0
    jrc_vote_fraction: float = 0.60
    min_part_ha: float = 0.25
    min_hole_ha: float = 0.50
    min_built_cut_ha: float = 0.25
    simplify_m: float = 11.0
    chaikin_segment_m: float = 30.0
    chaikin_iterations: int = 2


DEFAULT_PARAMS = RefineParams()


def polygonal(geom: BaseGeometry | None) -> BaseGeometry:
    """Return only the valid polygonal part of ``geom`` (Polygon or MultiPolygon)."""
    if geom is None or geom.is_empty:
        return Polygon()
    valid = geom if geom.is_valid else make_valid(geom)
    if valid.geom_type in ("Polygon", "MultiPolygon"):
        return valid
    parts = [g for g in getattr(valid, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return unary_union(parts) if parts else Polygon()


def _iter_polygons(geom: BaseGeometry) -> list[Polygon]:
    poly = polygonal(geom)
    if poly.is_empty:
        return []
    return list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]


def drop_small(geom: BaseGeometry, min_part_ha: float, min_hole_ha: float) -> BaseGeometry:
    """Drop polygon parts and fill holes smaller than the given areas."""
    kept = []
    for poly in _iter_polygons(geom):
        holes = [r for r in poly.interiors if Polygon(r).area >= min_hole_ha * 1e4]
        filled = Polygon(poly.exterior, holes)
        if filled.area >= min_part_ha * 1e4:
            kept.append(filled)
    return polygonal(unary_union(kept)) if kept else Polygon()


def chaikin_smooth(geom: BaseGeometry, segment_m: float, iterations: int) -> BaseGeometry:
    """Round polygon corners with Chaikin corner cutting.

    Rings are densified to ``segment_m`` first, so a cut moves a corner by only a few metres
    even where OSM has shoreline segments hundreds of metres long.
    """

    def _smooth_ring(ring: Any) -> np.ndarray:
        pts = np.asarray(shapely.segmentize(ring, segment_m).coords)[:-1, :2]
        for _ in range(iterations):
            nxt = np.roll(pts, -1, axis=0)
            out = np.empty((2 * len(pts), 2))
            out[0::2] = 0.75 * pts + 0.25 * nxt
            out[1::2] = 0.25 * pts + 0.75 * nxt
            pts = out
        return np.vstack([pts, pts[:1]])

    smoothed = [
        make_valid(Polygon(_smooth_ring(p.exterior), [_smooth_ring(r) for r in p.interiors]))
        for p in _iter_polygons(geom)
    ]
    return polygonal(unary_union(smoothed)) if smoothed else Polygon()


def mask_to_geometry(mask: np.ndarray, transform: Affine) -> BaseGeometry:
    """Vectorize a boolean raster mask into a polygonal geometry (4-connected)."""
    arr = mask.astype(np.uint8)
    polys = [shape(g) for g, _ in shapes(arr, mask=arr.astype(bool), connectivity=4, transform=transform)]
    return polygonal(unary_union(polys)) if polys else Polygon()


def _opened(geom: BaseGeometry, radius_m: float) -> BaseGeometry:
    """Morphological opening with mitred corners, so straight pixel edges stay put."""
    eroded = geom.buffer(-radius_m, join_style="mitre")
    return polygonal(eroded.buffer(radius_m, join_style="mitre").intersection(geom))


def water_year_count(
    stacks: Mapping[int, np.ndarray], params: RefineParams = DEFAULT_PARAMS
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(n_water_years, always_built)`` for yearly ``(9, H, W)`` GeoTIFF stacks."""
    if not stacks:
        raise ValueError("At least one yearly stack is required.")
    shapes_seen = {s.shape for s in stacks.values()}
    if len(shapes_seen) != 1:
        raise ValueError(f"Yearly stacks are not aligned: {sorted(shapes_seen)}")

    hw = next(iter(shapes_seen))[1:]
    n_water = np.zeros(hw, dtype=np.uint8)
    always_built = np.ones(hw, dtype=bool)
    for stack in stacks.values():
        b3, b8 = stack[_B3].astype(np.float64), stack[_B8].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ndwi = (b3 - b8) / (b3 + b8 + 1e-6)
            built = (np.rint(stack[_DW]) == _DW_BUILT) | (stack[_OB] > params.ob_built_threshold)
            dw_water = (np.rint(stack[_DW]) == _DW_WATER) & (ndwi > params.dw_min_ndwi)
            water = dw_water | (ndwi > params.ndwi_threshold)
        n_water += (water & ~built).astype(np.uint8)
        always_built &= built
    return n_water, always_built & (n_water == 0)


def refine_core_geometry(
    osm_geom: BaseGeometry,
    stacks: Mapping[int, np.ndarray],
    transform: Affine,
    allowed_geom: BaseGeometry | None = None,
    jrc_geom: BaseGeometry | None = None,
    params: RefineParams = DEFAULT_PARAMS,
) -> BaseGeometry:
    """Build the refined lakebed polygon from ``osm_geom`` and a 10 m water consensus.

    ``allowed_geom`` clips water found outside OSM (e.g. so a 100 m buffer fits the locked grid).
    ``jrc_geom`` is the 30 m JRC extent, used only to corroborate single-year water patches.
    """
    osm = polygonal(osm_geom)
    if osm.is_empty:
        raise ValueError("osm_lake geometry is empty; cannot refine.")

    n_water, always_built = water_year_count(stacks, params)
    needed = min(params.min_water_years, len(stacks))
    water = _opened(mask_to_geometry(n_water >= needed, transform), params.opening_m)
    if jrc_geom is not None and needed > 1:
        known = osm.union(water)
        once = _opened(mask_to_geometry(n_water >= 1, transform).difference(known), params.opening_m)
        backed = [
            p
            for p in _iter_polygons(once)
            if p.area >= params.min_part_ha * 1e4
            and p.intersection(jrc_geom).area >= params.jrc_vote_fraction * p.area
        ]
        water = polygonal(unary_union([water, *backed]))
    if allowed_geom is not None:
        water = polygonal(water.intersection(allowed_geom))

    reach = osm.buffer(params.connect_tolerance_m)
    connected = [
        p
        for p in _iter_polygons(water.difference(osm))
        if p.area >= params.min_part_ha * 1e4 and p.intersects(reach)
    ]
    core = unary_union([osm, *connected])
    # Close one-pixel slivers between the OSM line and the raster water edge. The radius stays
    # below half a road width so a highway between twin basins is not swallowed into the lake.
    core = core.buffer(params.closing_m).buffer(-params.closing_m)

    built = _opened(mask_to_geometry(always_built, transform), 10.0)
    built = drop_small(built, params.min_built_cut_ha, 0.0)
    core = _opened(polygonal(core.difference(built)), params.opening_m / 2.0)

    core = drop_small(core, params.min_part_ha, params.min_hole_ha)
    core = polygonal(core.simplify(params.simplify_m, preserve_topology=True))
    core = chaikin_smooth(core, params.chaikin_segment_m, params.chaikin_iterations)
    core = drop_small(core, params.min_part_ha, params.min_hole_ha)
    if core.is_empty:
        raise ValueError("Refinement produced an empty core_lake geometry.")
    return core


def load_lake_stacks(
    lake_dir: Path, years: Sequence[int], grid_row: Mapping[str, Any]
) -> tuple[dict[int, np.ndarray], Affine]:
    """Load yearly GeoTIFFs for a lake, requiring an exact match with the locked grid."""
    scale = float(grid_row["scale_m"])
    expected = from_origin(float(grid_row["bbox_minx"]), float(grid_row["bbox_maxy"]), scale, scale)
    hw = (int(grid_row["height_px"]), int(grid_row["width_px"]))

    stacks: dict[int, np.ndarray] = {}
    for year in years:
        path = Path(lake_dir) / f"{year}.tif"
        if not path.is_file():
            continue
        with rasterio.open(path) as src:
            if (
                src.crs is None
                or src.crs.to_string() != str(grid_row["crs"])
                or (src.height, src.width) != hw
                or not src.transform.almost_equals(expected, precision=1e-5)
            ):
                raise ValueError(f"{path} is not aligned with the locked grid.")
            stacks[int(year)] = src.read()
    return stacks, expected


def locked_box(grid_row: Mapping[str, Any]) -> BaseGeometry:
    """Locked export bounding box of a grid CSV row."""
    return box(*(float(grid_row[k]) for k in ("bbox_minx", "bbox_miny", "bbox_maxx", "bbox_maxy")))


def stair_corners_per_km(geom: BaseGeometry, min_step_m: float = 9.0) -> float:
    """Right-angle corners between axis-aligned edges, per km of outline.

    Vectorized pixels score high (the old OSM + 30 m JRC outlines scored 4-16 per km). A real or
    smoothed shoreline scores close to zero.
    """
    corners, length = 0, 0.0
    for poly in _iter_polygons(geom):
        for ring in (poly.exterior, *poly.interiors):
            # Merge collinear vertices first, so densified outlines cannot hide long runs.
            xy = np.asarray(ring.simplify(0.01).coords)[:, :2]
            d = np.abs(np.diff(xy, axis=0))
            seg = np.hypot(d[:, 0], d[:, 1])
            length += float(seg.sum())
            horizontal = (d[:, 1] < 0.02 * seg) & (seg >= min_step_m)
            vertical = (d[:, 0] < 0.02 * seg) & (seg >= min_step_m)
            corners += int((horizontal & np.roll(vertical, -1)).sum())
            corners += int((vertical & np.roll(horizontal, -1)).sum())
    return 1000.0 * corners / length if length else 0.0
