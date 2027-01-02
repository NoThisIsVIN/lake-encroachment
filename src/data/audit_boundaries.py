"""Render per-lake boundary audit images and metrics for visual inspection.

Writes to a gitignored folder (default ``cache/boundary_audit/``):
- ``<lake_id>_s2.png``      4 years x (true colour, false-colour NIR) 10 m Sentinel-2 with overlays
- ``<lake_id>_wayback.png`` whole-lake Esri World Imagery Wayback overview with overlays
- ``metrics.csv``           area, stair-step, and pre-existing-building counts, before vs. after

Usage:
    uv run python -m src.data.audit_boundaries \\
        --boundaries-dir data/manifests/full_boundaries --raw-dir data/raw/full

Overlays: cyan = refined ``core_lake``, pink = ``osm_lake``, purple = ``jrc_historical``,
orange = ``buffered_roi``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry.base import BaseGeometry

from src.data.highres_imagery import render_highres_strip
from src.data.refine_boundaries import load_lake_stacks, stair_corners_per_km

DEFAULT_OUT_DIR = Path("cache/boundary_audit")
_LAYER_STYLES: tuple[tuple[str, tuple[int, int, int], int], ...] = (
    ("buffered_roi", (251, 146, 60), 1),
    ("jrc_historical", (192, 132, 252), 1),
    ("osm_lake", (244, 114, 182), 2),
    ("core_lake", (0, 229, 255), 2),
)
_TRUE_COLOUR = (2, 1, 0)
_FALSE_COLOUR = (3, 2, 1)


def _panel(
    stack: np.ndarray,
    transform: Affine,
    bands: tuple[int, int, int],
    hi: float,
    layers: dict[str, BaseGeometry],
    scale: int,
    title: str,
) -> Image.Image:
    rgb = np.clip(np.nan_to_num(stack[list(bands)]) / hi, 0.0, 1.0) ** 0.7
    arr = (np.moveaxis(rgb, 0, 2) * 255).astype(np.uint8)
    img = Image.fromarray(arr).resize(
        (arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.BICUBIC
    )
    draw = ImageDraw.Draw(img)
    for layer, color, width in _LAYER_STYLES:
        geom = layers.get(layer)
        for poly in getattr(geom, "geoms", [geom]) if geom is not None else []:
            if poly.geom_type != "Polygon":
                continue
            for ring in (poly.exterior, *poly.interiors):
                pts = [
                    ((x - transform.c) / transform.a * scale, (y - transform.f) / transform.e * scale)
                    for x, y, *_ in ring.coords
                ]
                draw.line(pts, fill=color, width=width)
    draw.text((6, 4), title, fill=(250, 204, 21))
    return img


def render_sentinel2_audit(
    stacks: dict[int, np.ndarray],
    transform: Affine,
    layers: dict[str, BaseGeometry],
    lake_id: str,
    panel_px: int = 470,
) -> Image.Image:
    """Render a years x (RGB, NIR) contact sheet with all boundary layers overlaid."""
    height = next(iter(stacks.values())).shape[1]
    scale = max(2, round(panel_px / height))
    rows = [
        [_panel(s, transform, _TRUE_COLOUR, 0.25, layers, scale, f"{lake_id} {y} RGB") for y, s in stacks.items()],
        [_panel(s, transform, _FALSE_COLOUR, 0.45, layers, scale, f"{y} NIR") for y, s in stacks.items()],
    ]
    w, h = rows[0][0].size
    sheet = Image.new("RGB", ((w + 4) * len(stacks) - 4, 2 * h + 4))
    for r, panels in enumerate(rows):
        for c, img in enumerate(panels):
            sheet.paste(img, (c * (w + 4), r * (h + 4)))
    return sheet


def _built_px(geom: BaseGeometry | None, stack: np.ndarray, transform: Affine) -> int:
    """Count pixels inside ``geom`` already built (Dynamic World) in ``stack``."""
    if geom is None or geom.is_empty:
        return 0
    inside = rasterize([(geom, 1)], out_shape=stack.shape[1:], transform=transform, dtype=np.uint8)
    return int((inside.astype(bool) & (np.rint(stack[7]) == 6)).sum())


def audit_boundaries(
    boundaries_dir: Path,
    raw_dir: Path,
    out_dir: Path = DEFAULT_OUT_DIR,
    years: tuple[int, ...] = (2019, 2021, 2023, 2025),
    wayback: bool = True,
) -> pd.DataFrame:
    """Render audit images for every lake and return the before/after metrics table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gpkg = boundaries_dir / "lakes_boundaries.gpkg"
    by_layer = {
        name: gpd.read_file(gpkg, layer=name).set_index("lake_id").geometry for name, _, _ in _LAYER_STYLES
    }
    rows: list[dict[str, Any]] = []
    for grid in pd.read_csv(boundaries_dir / "lakes_locked_grid.csv").to_dict("records"):
        lake_id = str(grid["lake_id"])
        layers = {name: geoms[lake_id] for name, geoms in by_layer.items() if lake_id in geoms.index}
        stacks, transform = load_lake_stacks(raw_dir / lake_id, list(years), grid)
        render_sentinel2_audit(stacks, transform, layers, lake_id).save(out_dir / f"{lake_id}_s2.png")

        failed = total = 0
        if wayback:
            candidate = {
                "lake_id": lake_id, "row_px": 0, "col_px": 0,
                "t1_year": years[0], "t2_year": years[1], "t3_year": years[-1],
            }  # fmt: skip
            png, meta = render_highres_strip(
                candidate,
                boundaries_dir,
                view_mode="overview",
                reference_layers=("osm_lake", "jrc_historical"),
                show_patch_box=False,
            )
            failed, total = int(meta["failed_tiles"]), int(meta["tiles_total"])
            if failed < total:
                (out_dir / f"{lake_id}_wayback.png").write_bytes(png)

        core, old = layers["core_lake"], layers.get("jrc_historical")
        first = stacks[min(stacks)]
        rows.append(
            {
                "lake_id": lake_id,
                "split": grid["split"],
                "osm_ha": round(layers["osm_lake"].area / 1e4, 1),
                "jrc_ref_ha": round(old.area / 1e4, 1) if old is not None else None,
                "core_ha": round(core.area / 1e4, 1),
                "jrc_ref_stairs_per_km": round(stair_corners_per_km(old), 1) if old is not None else None,
                "core_stairs_per_km": round(stair_corners_per_km(core), 1),
                "jrc_ref_built_px_t0": _built_px(old, first, transform),
                "core_built_px_t0": _built_px(core, first, transform),
                "wayback_tiles_failed": f"{failed}/{total}" if wayback else "skipped",
            }
        )
        print(f"Rendered audit images for {lake_id}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nSaved audit images and metrics.csv to {out_dir}")
    if wayback and not df.empty and not list(out_dir.glob("*_wayback.png")):
        print("[WARN] Wayback tiles were unreachable: the sub-metre audit has NOT been done.")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render boundary audit images for every lake.")
    parser.add_argument("--boundaries-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-wayback", action="store_true", help="Only render local Sentinel-2 sheets.")
    args = parser.parse_args(argv)
    audit_boundaries(
        boundaries_dir=args.boundaries_dir,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        wayback=not args.no_wayback,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
