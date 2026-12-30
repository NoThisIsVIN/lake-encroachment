"""Stage 1 (Phase 2): Reproducible lake discovery and validation for the 25-30 lake manifest.

Uses OSMnx (aligned with ``src.data.build_boundaries.fetch_osm_lake_polygon``) and
Google Earth Engine (``JRC/GSW1_4/GlobalSurfaceWater``,
``GOOGLE/Research/open-buildings-temporal/v1``, and ``GOOGLE/DYNAMICWORLD/V1``)
to verify and curate ``data/manifests/full_lakes.csv``.

Usage:
    uv run python -m src.data.discover_lakes --out-manifest data/manifests/full_lakes.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import time
import ee
import geopandas as gpd
import osmnx as ox
import pandas as pd
import requests
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from src.data.build_boundaries import (
    fetch_jrc_intersecting_polygon,
    fetch_osm_lake_polygon,
    validate_manifest,
)
from src.data.config import DEFAULT_CONFIG_PATH, haversine_km, load_config
from src.gee_auth import initialize_ee

MANIFEST_COLUMNS = [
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
]

FORBIDDEN_WATER_KEYWORDS = (
    "kolleru",
    "fishpond",
    "fish pond",
    "aquaculture",
    "prawn",
    "shrimp",
    "ash pond",
    "ashpond",
    "wastewater",
    "sewage",
    "effluent",
    "canal",
    "river",
    "drain",
)

PILOT_REQUIRED_SPLITS = {
    "chennai_ambattur_lake": ("chennai", "train"),
    "chennai_velachery_lake": ("chennai", "train"),
    "guntur_lakaram_lake": ("guntur_200km", "test"),
}


@dataclass(frozen=True)
class LakeCandidate:
    """Curated candidate lake specification prior to live OSM + Earth Engine verification."""

    lake_id: str
    name: str
    region: str
    split: str
    lat: float
    lon: float
    osm_ids: str
    search_radius_m: int
    source: str
    role_summary: str


# Balanced 28-lake curated pool (23 Chennai train + 5 Guntur-belt 200 km held-out test).
# Matches configs/project_config.yaml: target_total_lakes=28, held_out_test_lakes=5.
CANDIDATE_LAKES: tuple[LakeCandidate, ...] = (
    # ------------------------------------------------------------------
    # Chennai Training Region (23 lakes: 2 pilot + 21 balanced additions)
    # ------------------------------------------------------------------
    LakeCandidate(
        lake_id="chennai_ambattur_lake",
        name="Ambattur Lake",
        region="chennai",
        split="train",
        lat=13.10643,
        lon=80.14299,
        osm_ids="way/25391800",
        search_radius_m=2500,
        source="osm+jrc",
        role_summary="Pilot urban Chennai lake with edge encroachment and weeds",
    ),
    LakeCandidate(
        lake_id="chennai_velachery_lake",
        name="Velachery Lake",
        region="chennai",
        split="train",
        lat=12.98819,
        lon=80.21236,
        osm_ids="way/25504265",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="Pilot compact urban Chennai lake with encroachment and water hyacinth",
    ),
    LakeCandidate(
        lake_id="chennai_korattur_lake",
        name="Korattur Lake",
        region="chennai",
        split="train",
        lat=13.12271,
        lon=80.18089,
        osm_ids="way/25474612",
        search_radius_m=2500,
        source="osm+jrc",
        role_summary="Large North-West Chennai urban lake with heavy weed cover and edge urbanization",
    ),
    LakeCandidate(
        lake_id="chennai_retteri_lake",
        name="Retteri Lake",
        region="chennai",
        split="train",
        lat=13.14506,
        lon=80.21244,
        osm_ids="way/25474749;way/26800736",
        search_radius_m=2500,
        source="osm+jrc",
        role_summary="North Chennai twin-basin urban lake with strong shoreline building growth",
    ),
    LakeCandidate(
        lake_id="chennai_thiruninravur_lake",
        name="Thiruninravur Lake",
        region="chennai",
        split="train",
        lat=13.11219,
        lon=80.01651,
        osm_ids="way/25468747",
        search_radius_m=3000,
        source="osm+jrc",
        role_summary="Large West Chennai peri-urban lake with persistent weeds and fringe urbanization",
    ),
    LakeCandidate(
        lake_id="chennai_pakkam_lake",
        name="Pakkam Lake",
        region="chennai",
        split="train",
        lat=13.13215,
        lon=80.02073,
        osm_ids="way/138337748",
        search_radius_m=2200,
        source="osm+jrc",
        role_summary="West Chennai peri-urban tank with core/edge building expansion and dense vegetation",
    ),
    LakeCandidate(
        lake_id="chennai_ayanambakkam_lake",
        name="Ayanambakkam Lake",
        region="chennai",
        split="train",
        lat=13.07487,
        lon=80.13363,
        osm_ids="way/1237456198",
        search_radius_m=2000,
        source="osm+jrc",
        role_summary="West Chennai urban lake with strong seasonal drawdown, weeds, and shoreline construction",
    ),
    LakeCandidate(
        lake_id="chennai_avadi_lake",
        name="Avadi Lake",
        region="chennai",
        split="train",
        lat=13.10667,
        lon=80.10557,
        osm_ids="relation/11180365",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="Urban West Chennai lake with stable open water and active shoreline building growth",
    ),
    LakeCandidate(
        lake_id="chennai_madambakkam_lake",
        name="Madambakkam Lake",
        region="chennai",
        split="train",
        lat=12.91034,
        lon=80.16530,
        osm_ids="relation/17972561",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="South Chennai suburban lake with active residential edge construction",
    ),
    LakeCandidate(
        lake_id="chennai_araabath_lake",
        name="Araabath Lake",
        region="chennai",
        split="train",
        lat=13.12563,
        lon=80.13760,
        osm_ids="way/138307626",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="Compact North-West Chennai urban lake with severe residential encroachment",
    ),
    LakeCandidate(
        lake_id="chennai_thiruneermalai_lake",
        name="Thiruneermalai Lake",
        region="chennai",
        split="train",
        lat=12.95389,
        lon=80.12306,
        osm_ids="way/23648233",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="South-West Chennai urban lake with documented shoreline and interior building gain",
    ),
    LakeCandidate(
        lake_id="chennai_ayapakkam_lake",
        name="Ayapakkam Lake",
        region="chennai",
        split="train",
        lat=13.10066,
        lon=80.12872,
        osm_ids="way/34618168",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="West Chennai urban lake with severe water-hyacinth weeds and perimeter construction",
    ),
    LakeCandidate(
        lake_id="chennai_sembakkam_lake",
        name="Sembakkam Lake",
        region="chennai",
        split="train",
        lat=12.93262,
        lon=80.15405,
        osm_ids="way/26433707",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="South Chennai dense urban lake with shoreline encroachment and intermittent weeds",
    ),
    LakeCandidate(
        lake_id="chennai_keelkatalai_lake",
        name="Keelkatalai Lake",
        region="chennai",
        split="train",
        lat=12.94945,
        lon=80.17856,
        osm_ids="relation/13671410",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="South Chennai urban lake with perimeter urbanization and seasonal level variation",
    ),
    LakeCandidate(
        lake_id="chennai_perumbakkam_lake",
        name="Perumbakkam Lake",
        region="chennai",
        split="train",
        lat=12.89696,
        lon=80.18903,
        osm_ids="way/30424450",
        search_radius_m=1800,
        source="osm+jrc",
        role_summary="South Chennai IT-corridor lake with open water and ongoing fringe construction",
    ),
    LakeCandidate(
        lake_id="chennai_narayanapuram_lake",
        name="Narayanapuram Lake",
        region="chennai",
        split="train",
        lat=12.94681,
        lon=80.20231,
        osm_ids="relation/11915438",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="Compact South Chennai urban lake surrounded by dense residential encroachment",
    ),
    LakeCandidate(
        lake_id="chennai_padur_lake",
        name="Padur Lake",
        region="chennai",
        split="train",
        lat=12.80210,
        lon=80.21262,
        osm_ids="way/98357640",
        search_radius_m=1800,
        source="osm+jrc",
        role_summary="OMR growth-corridor lake with rapid built-up expansion and partial weeds",
    ),
    LakeCandidate(
        lake_id="chennai_nanmangalam_lake",
        name="Nanmangalam Lake",
        region="chennai",
        split="train",
        lat=12.93921,
        lon=80.16657,
        osm_ids="way/28260431",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="South Chennai suburban lake with seasonal/weed transition and shoreline growth",
    ),
    LakeCandidate(
        lake_id="chennai_porur_lake",
        name="Porur Lake",
        region="chennai",
        split="train",
        lat=13.03224,
        lon=80.14984,
        osm_ids="way/23633592",
        search_radius_m=1800,
        source="osm+jrc",
        role_summary="Major West Chennai drinking-water lake with stable open water and urban perimeter",
    ),
    LakeCandidate(
        lake_id="chennai_chitlapakkam_lake",
        name="Chitlapakkam Lake",
        region="chennai",
        split="train",
        lat=12.93429,
        lon=80.13630,
        osm_ids="way/23648229",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="Restored South Chennai urban lake contrasting dry-to-refilled water recovery",
    ),
    LakeCandidate(
        lake_id="chennai_somangalam_lake",
        name="Somangalam Lake",
        region="chennai",
        split="train",
        lat=12.94554,
        lon=80.02760,
        osm_ids="way/25921389",
        search_radius_m=2000,
        source="osm+jrc",
        role_summary="Peri-urban West Chennai seasonal lake with pronounced water-vegetation cycles",
    ),
    LakeCandidate(
        lake_id="chennai_manivakkam_lake",
        name="Manivakkam Lake",
        region="chennai",
        split="train",
        lat=12.87973,
        lon=80.05877,
        osm_ids="way/32066592",
        search_radius_m=1600,
        source="osm+jrc",
        role_summary="Peri-urban South-West Chennai lake with strong seasonal drawdown and aquatic weeds",
    ),
    LakeCandidate(
        lake_id="chennai_mambakkam_lake",
        name="Mambakkam Lake",
        region="chennai",
        split="train",
        lat=12.85039,
        lon=80.16012,
        osm_ids="way/82883544",
        search_radius_m=1600,
        source="osm+jrc",
        role_summary="Intact peri-urban South Chennai control lake with minimal building pressure",
    ),
    # ------------------------------------------------------------------
    # Held-Out Guntur 200 km Test Region (EXACTLY 5 lakes; zero Kolleru)
    # ------------------------------------------------------------------
    LakeCandidate(
        lake_id="guntur_lakaram_lake",
        name="Lakaram Lake (Khammam)",
        region="guntur_200km",
        split="test",
        lat=17.24550,
        lon=80.15750,
        osm_ids="way/835307873;way/835307874",
        search_radius_m=2000,
        source="osm+jrc",
        role_summary="Pilot held-out urban lake in Khammam (~108.5 km NNW of Guntur); weeds, seasonal, shoreline pressure",
    ),
    LakeCandidate(
        lake_id="guntur_pullareddy_cheruvu_suryapet",
        name="Pullareddy Cheruvu (Suryapet)",
        region="guntur_200km",
        split="test",
        lat=17.12963,
        lon=79.62368,
        osm_ids="way/347069124",
        search_radius_m=1800,
        source="osm+jrc",
        role_summary="Held-out urban lake in Suryapet (~126.0 km NW of Guntur); strong shoreline construction and weeds",
    ),
    LakeCandidate(
        lake_id="guntur_miryalaguda_lake",
        name="Hydla Puram Lake (Miryalaguda, Nalgonda)",
        region="guntur_200km",
        split="test",
        lat=16.87329,
        lon=79.57613,
        osm_ids="way/57007408",
        search_radius_m=1500,
        source="osm+jrc",
        role_summary="Held-out urban lake in Miryalaguda/Nalgonda (~111.2 km WNW of Guntur); expanding edge plots and weeds",
    ),
    LakeCandidate(
        lake_id="guntur_krosuru_cheruvu",
        name="Krosuru Cheruvu (Palnadu, Guntur)",
        region="guntur_200km",
        split="test",
        lat=16.54016,
        lon=80.13092,
        osm_ids="way/542065368",
        search_radius_m=2000,
        source="osm+jrc",
        role_summary="Held-out town-edge lake in Palnadu (~41.7 km WNW of Guntur); urban edge growth with seasonal/weed cycles",
    ),
    LakeCandidate(
        lake_id="guntur_pelluru_lake_ongole",
        name="Pelluru Lake (Ongole)",
        region="guntur_200km",
        split="test",
        lat=15.45212,
        lon=80.04194,
        osm_ids="way/558735648",
        search_radius_m=1800,
        source="osm+jrc",
        role_summary="Held-out intact seasonal control lake near Ongole (~104.0 km SSW of Guntur); dry-bed to full-water refill",
    ),
)


def has_forbidden_water_keyword(text: str) -> bool:
    """Return True if a lake name, ID, or note contains excluded water-type keywords."""
    lowered = text.lower()
    return any(kw in lowered for kw in FORBIDDEN_WATER_KEYWORDS)


def check_disjoint_geometries(geoms_by_id: dict[str, BaseGeometry]) -> None:
    """Verify no two curated lakes share overlapping core polygons."""
    ids = list(geoms_by_id.keys())
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            inter = geoms_by_id[a].intersection(geoms_by_id[b])
            if not inter.is_empty and inter.area > 1.0:
                raise ValueError(
                    f"Core lake polygons overlap between '{a}' and '{b}' "
                    f"(overlap area {inter.area / 10000.0:.2f} ha)."
                )


def format_discovery_note(
    role_summary: str,
    core_area_ha: float,
    jrc_area_ha: float,
    jrc_occ_water: float,
    ob_gain_buf_ha: float,
    dw_built_gain_ha: float,
    veg_max_frac: float,
    wat_span_frac: float,
) -> str:
    """Build a concise, informative manifest note capturing verified discovery metrics."""
    return (
        f"{role_summary} | "
        f"core={core_area_ha:.1f}ha, jrc={jrc_area_ha:.1f}ha (occ={jrc_occ_water:.0f}%), "
        f"ob17->23=+{ob_gain_buf_ha:.2f}ha, dw_built19->23=+{dw_built_gain_ha:.2f}ha, "
        f"veg_max={veg_max_frac:.0%}, wat_span={wat_span_frac:.0%}"
    )


def validate_full_manifest_rules(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Enforce Phase-2 full-manifest curation constraints on top of validate_manifest."""
    validate_manifest(df, cfg)

    if list(df.columns) != MANIFEST_COLUMNS:
        raise ValueError(
            f"Manifest columns mismatch: expected {MANIFEST_COLUMNS}, got {list(df.columns)}"
        )

    if not (25 <= len(df) <= 30):
        raise ValueError(f"Expected 25-30 total lakes, got {len(df)}.")

    test_region = cfg["geography"]["test_region"]
    train_region = cfg["geography"]["train_region"]

    test_rows = df[(df["split"] == "test") & (df["region"] == test_region)]
    train_rows = df[(df["split"] == "train") & (df["region"] == train_region)]

    expected_test = int(cfg["splits"]["held_out_test_lakes"])
    if len(test_rows) != expected_test:
        raise ValueError(
            f"Expected exactly {expected_test} test lakes in '{test_region}', got {len(test_rows)}."
        )
    if len(train_rows) != len(df) - expected_test:
        raise ValueError(
            f"All non-test lakes must have region='{train_region}' and split='train'."
        )

    # Check required pilot lakes preserved with exact region & split
    by_id = df.set_index("lake_id")
    for pilot_id, (req_region, req_split) in PILOT_REQUIRED_SPLITS.items():
        if pilot_id not in by_id.index:
            raise ValueError(f"Required pilot lake missing from full manifest: '{pilot_id}'.")
        row = by_id.loc[pilot_id]
        if row["region"] != req_region or row["split"] != req_split:
            raise ValueError(
                f"Pilot lake '{pilot_id}' must have region='{req_region}', split='{req_split}', "
                f"got region={row['region']!r}, split={row['split']!r}."
            )

    # Check all osm_ids non-empty and globally unique across rows
    seen_osm_ids: dict[str, str] = {}
    for _, row in df.iterrows():
        lake_id = str(row["lake_id"])
        name = str(row["name"])
        if has_forbidden_water_keyword(f"{lake_id} {name}"):
            raise ValueError(f"Forbidden water-body keyword in '{name}' ({lake_id}).")

        raw_ids = "" if pd.isna(row["osm_ids"]) else str(row["osm_ids"]).strip()
        if not raw_ids:
            raise ValueError(f"Empty osm_ids for lake '{lake_id}'.")
        for tok in raw_ids.split(";"):
            tok = tok.strip().lower()
            if "/" not in tok:
                raise ValueError(f"Malformed OSM ID '{tok}' for lake '{lake_id}'.")
            el_type, el_num = tok.split("/", 1)
            if el_type not in {"way", "relation"} or not el_num.isdigit():
                raise ValueError(f"Invalid OSM ID '{tok}' for lake '{lake_id}'.")
            if tok in seen_osm_ids:
                raise ValueError(
                    f"Duplicate OSM ID '{tok}' shared by '{seen_osm_ids[tok]}' and '{lake_id}'."
                )
            seen_osm_ids[tok] = lake_id


def compute_ee_change_metrics(
    core_geoms_utm: dict[str, BaseGeometry],
    cfg: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Compute JRC GSW, Open Buildings 2017->2023, and Dynamic World 2019-2023 stats in GEE."""
    target_crs = cfg["imagery"]["crs"]
    buffer_m = float(cfg["imagery"]["shoreline_buffer_m"])

    jrc = ee.Image(cfg["gee_collections"]["jrc_gsw"])
    jrc_max = jrc.select("max_extent").unmask(0).gt(0)
    jrc_occ = jrc.select("occurrence").unmask(0)

    ob_col = ee.ImageCollection(cfg["gee_collections"]["open_buildings_temporal"])
    ob_2017 = ob_col.filterDate("2017-01-01", "2018-01-01").select("building_presence").mosaic().unmask(0)
    ob_2023 = ob_col.filterDate("2023-01-01", "2024-01-01").select("building_presence").mosaic().unmask(0)
    ob_gain = ob_2023.gt(0.35).And(ob_2017.lt(0.25))

    dw_col = ee.ImageCollection(cfg["gee_collections"]["dynamic_world"]).select("label")
    start_mmdd = cfg["imagery"]["composite_start_mmdd"]
    end_mmdd = cfg["imagery"]["composite_end_mmdd"]
    dw_2019 = dw_col.filterDate(f"2019-{start_mmdd}", f"2019-{end_mmdd}").mode()
    dw_2021 = dw_col.filterDate(f"2021-{start_mmdd}", f"2021-{end_mmdd}").mode()
    dw_2023 = dw_col.filterDate(f"2023-{start_mmdd}", f"2023-{end_mmdd}").mode()

    px_area_ha = ee.Image.pixelArea().divide(10000.0)

    buf_stack = ee.Image.cat([
        jrc_occ.updateMask(jrc_max).rename("jrc_occ_water"),
        ob_2017.gt(0.35).multiply(px_area_ha).rename("ob17_buf_ha"),
        ob_2023.gt(0.35).multiply(px_area_ha).rename("ob23_buf_ha"),
        ob_gain.multiply(px_area_ha).rename("ob_gain_buf_ha"),
        dw_2023.eq(6).And(dw_2019.neq(6)).unmask(0).multiply(px_area_ha).rename("dw_built_gain_ha"),
    ])

    def _veg(img: ee.Image) -> ee.Image:
        return img.eq(2).Or(img.eq(3)).Or(img.eq(4)).Or(img.eq(5)).unmask(0)

    core_stack = ee.Image.cat([
        jrc_occ.rename("jrc_occ_core"),
        dw_2019.eq(0).unmask(0).rename("wat19"),
        dw_2021.eq(0).unmask(0).rename("wat21"),
        dw_2023.eq(0).unmask(0).rename("wat23"),
        _veg(dw_2019).rename("veg19"),
        _veg(dw_2021).rename("veg21"),
        _veg(dw_2023).rename("veg23"),
        dw_2023.eq(6).unmask(0).rename("built23_core"),
    ])

    features = []
    for lake_id, core_utm in core_geoms_utm.items():
        buf_utm = make_valid(core_utm.buffer(buffer_m))
        core_wgs = (
            gpd.GeoSeries([core_utm.simplify(3.0, preserve_topology=True)], crs=target_crs)
            .to_crs("EPSG:4326")
            .iloc[0]
        )
        buf_wgs = (
            gpd.GeoSeries([buf_utm.simplify(5.0, preserve_topology=True)], crs=target_crs)
            .to_crs("EPSG:4326")
            .iloc[0]
        )
        features.append(
            ee.Feature(
                ee.Geometry(mapping(core_wgs)),
                {"lake_id": lake_id, "buf_geom": ee.Geometry(mapping(buf_wgs))},
            )
        )

    def _reduce(feat: ee.Feature) -> ee.Feature:
        core_g = feat.geometry()
        buf_g = ee.Geometry(feat.get("buf_geom"))
        buf_sum = buf_stack.select(
            ["ob17_buf_ha", "ob23_buf_ha", "ob_gain_buf_ha", "dw_built_gain_ha"]
        ).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=buf_g,
            scale=10,
            maxPixels=1e7,
            bestEffort=True,
        )
        occ_mean = buf_stack.select(["jrc_occ_water"]).reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buf_g,
            scale=30,
            maxPixels=1e7,
            bestEffort=True,
        )
        core_mean = core_stack.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=core_g,
            scale=10,
            maxPixels=1e7,
            bestEffort=True,
        )
        props = buf_sum.combine(occ_mean).combine(core_mean).set("lake_id", feat.get("lake_id"))
        return ee.Feature(None, props)

    info = ee.FeatureCollection(features).map(_reduce).getInfo()
    metrics: dict[str, dict[str, float]] = {}
    for feat in info["features"]:
        props = feat["properties"]
        lid = str(props["lake_id"])
        vals = {k: float(v) if v is not None else 0.0 for k, v in props.items() if k != "lake_id"}
        wat_vals = [vals["wat19"], vals["wat21"], vals["wat23"]]
        veg_vals = [vals["veg19"], vals["veg21"], vals["veg23"]]
        vals["wat_span"] = max(wat_vals) - min(wat_vals)
        vals["veg_max"] = max(veg_vals)
        metrics[lid] = vals
    return metrics


def _write_csv_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out_path.stem + "_", suffix=".tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False)
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


_OVERPASS_MIRRORS = [
    "https://overpass.openstreetmap.fr/api",
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
]


def _fetch_osm_with_retry(
    lat: float,
    lon: float,
    search_radius_m: float,
    osm_ids_str: str,
    target_crs: str,
    min_lake_area_ha: float,
    mirrors: list[str],
) -> BaseGeometry:
    """Resolve OSM polygon via build_boundaries.fetch_osm_lake_polygon with sticky Overpass failover."""
    last_err: Exception | None = None
    for attempt in range(2):
        for idx, mirror in enumerate(list(mirrors)):
            ox.settings.overpass_url = mirror
            ox.settings.requests_timeout = 25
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
            except Exception as err:
                # Re-raise genuine manifest/OSM-ID validation errors immediately,
                # but fail over across mirrors on HTTP/network/Overpass errors.
                is_network = isinstance(err, requests.RequestException) or (
                    type(err).__module__.startswith("osmnx")
                )
                if isinstance(err, ValueError) and not is_network:
                    raise
                last_err = err
                print(
                    f"    Overpass mirror {mirror} failed ({type(err).__name__}), trying next...",
                    flush=True,
                )
        time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"All Overpass mirrors failed for ({lat}, {lon}): {last_err}") from last_err


def discover_and_validate_lakes(
    out_manifest: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    out_metrics: Path | None = None,
    candidates: tuple[LakeCandidate, ...] = CANDIDATE_LAKES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify all curated candidates via OSMnx + Earth Engine and write full_lakes.csv."""
    ox.settings.use_cache = True
    ox.settings.requests_timeout = 25
    ox.settings.overpass_rate_limit = False

    cfg = load_config(config_path)
    project = initialize_ee()
    if project is None:
        raise RuntimeError("Earth Engine initialization failed. Check ADC credentials first.")

    target_crs = cfg["imagery"]["crs"]
    min_area_ha = float(cfg["geography"]["min_lake_area_ha"])
    test_region = cfg["geography"]["test_region"]
    center_lat = float(cfg["geography"]["test_center_lat"])
    center_lon = float(cfg["geography"]["test_center_lon"])
    max_radius_km = float(cfg["geography"]["test_radius_km"])

    core_geoms_utm: dict[str, BaseGeometry] = {}
    geom_stats: dict[str, dict[str, float]] = {}
    mirrors = list(_OVERPASS_MIRRORS)

    print(f"Verifying {len(candidates)} candidate lakes via OSMnx + JRC GSW...", flush=True)
    for cand in candidates:
        if has_forbidden_water_keyword(f"{cand.lake_id} {cand.name}"):
            raise ValueError(f"Candidate '{cand.name}' ({cand.lake_id}) matches excluded keywords.")

        osm_geom = _fetch_osm_with_retry(
            lat=cand.lat,
            lon=cand.lon,
            search_radius_m=float(cand.search_radius_m),
            osm_ids_str=cand.osm_ids,
            target_crs=target_crs,
            min_lake_area_ha=min_area_ha,
            mirrors=mirrors,
        )
        jrc_geom = fetch_jrc_intersecting_polygon(osm_geom, cfg)
        parts = [osm_geom] + ([jrc_geom] if jrc_geom is not None else [])
        core_geom = make_valid(unary_union(parts))

        osm_area_ha = float(osm_geom.area / 10000.0)
        jrc_area_ha = float(jrc_geom.area / 10000.0) if jrc_geom is not None else 0.0
        core_area_ha = float(core_geom.area / 10000.0)

        # Area & JRC verification gates matching curation requirements
        if cand.region == test_region:
            dist_km = haversine_km(cand.lat, cand.lon, center_lat, center_lon)
            if dist_km > max_radius_km:
                raise ValueError(
                    f"Test lake '{cand.lake_id}' is {dist_km:.1f} km from Guntur (> {max_radius_km} km)."
                )
            if not (8.0 <= core_area_ha <= 500.0):
                raise ValueError(
                    f"Test lake '{cand.lake_id}' core_area_ha={core_area_ha:.2f} outside [8, 500] ha."
                )
        else:
            if not (min_area_ha <= core_area_ha <= 500.0):
                raise ValueError(
                    f"Train lake '{cand.lake_id}' core_area_ha={core_area_ha:.2f} outside [{min_area_ha}, 500] ha."
                )
            if jrc_area_ha < 3.0:
                raise ValueError(
                    f"Train lake '{cand.lake_id}' jrc_area_ha={jrc_area_ha:.2f} below 3.0 ha minimum."
                )

        core_geoms_utm[cand.lake_id] = core_geom
        geom_stats[cand.lake_id] = {
            "osm_area_ha": round(osm_area_ha, 2),
            "jrc_area_ha": round(jrc_area_ha, 2),
            "core_area_ha": round(core_area_ha, 2),
            "dist_guntur_km": round(haversine_km(cand.lat, cand.lon, center_lat, center_lon), 1),
        }
        print(
            f"  OK {cand.lake_id:36s} | {cand.split:5s} | "
            f"OSM={osm_area_ha:6.1f} ha | JRC={jrc_area_ha:6.1f} ha | Core={core_area_ha:6.1f} ha",
            flush=True,
        )

    check_disjoint_geometries(core_geoms_utm)

    print("\nComputing Earth Engine JRC occurrence + Open Buildings + Dynamic World signals...", flush=True)
    ee_metrics = compute_ee_change_metrics(core_geoms_utm, cfg)

    manifest_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    test_urban_signal_count = 0

    for cand in candidates:
        gstat = geom_stats[cand.lake_id]
        em = ee_metrics[cand.lake_id]

        if cand.region == test_region:
            if em["jrc_occ_water"] < 10.0:
                raise ValueError(
                    f"Test lake '{cand.lake_id}' JRC occurrence ({em['jrc_occ_water']:.1f}%) < 10%."
                )
            if em["ob_gain_buf_ha"] >= 0.40 or em["dw_built_gain_ha"] >= 1.0:
                test_urban_signal_count += 1

        note = format_discovery_note(
            role_summary=cand.role_summary,
            core_area_ha=gstat["core_area_ha"],
            jrc_area_ha=gstat["jrc_area_ha"],
            jrc_occ_water=em["jrc_occ_water"],
            ob_gain_buf_ha=em["ob_gain_buf_ha"],
            dw_built_gain_ha=em["dw_built_gain_ha"],
            veg_max_frac=em["veg_max"],
            wat_span_frac=em["wat_span"],
        )

        manifest_rows.append(
            {
                "lake_id": cand.lake_id,
                "name": cand.name,
                "region": cand.region,
                "split": cand.split,
                "lat": cand.lat,
                "lon": cand.lon,
                "osm_ids": cand.osm_ids,
                "search_radius_m": cand.search_radius_m,
                "source": cand.source,
                "notes": note,
            }
        )
        metric_rows.append(
            {
                "lake_id": cand.lake_id,
                "name": cand.name,
                "region": cand.region,
                "split": cand.split,
                **gstat,
                "jrc_occ_water": round(em["jrc_occ_water"], 1),
                "jrc_occ_core": round(em["jrc_occ_core"], 1),
                "ob17_buf_ha": round(em["ob17_buf_ha"], 2),
                "ob23_buf_ha": round(em["ob23_buf_ha"], 2),
                "ob_gain_buf_ha": round(em["ob_gain_buf_ha"], 2),
                "dw_built_gain_ha": round(em["dw_built_gain_ha"], 2),
                "veg_max": round(em["veg_max"], 2),
                "wat_span": round(em["wat_span"], 2),
            }
        )

    if test_urban_signal_count < 2:
        raise ValueError(
            f"Expected at least 2 held-out test lakes with urban/shoreline-change signal, "
            f"found {test_urban_signal_count}."
        )

    manifest_df = pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS)
    validate_full_manifest_rules(manifest_df, cfg)
    _write_csv_atomic(manifest_df, out_manifest)

    metrics_df = pd.DataFrame(metric_rows)
    if out_metrics is not None:
        _write_csv_atomic(metrics_df, out_metrics)

    print("\n=== Full Lake Discovery Verification Summary ===")
    print(metrics_df.to_string(index=False))
    print(
        f"\nWrote verified manifest ({len(manifest_df)} lakes: "
        f"{(manifest_df['split'] == 'train').sum()} train, "
        f"{(manifest_df['split'] == 'test').sum()} test) -> {out_manifest}"
    )
    return manifest_df, metrics_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover, verify (OSMnx + Earth Engine), and write the 25-30 lake manifest."
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("data/manifests/full_lakes.csv"),
        help="Output manifest CSV path.",
    )
    parser.add_argument(
        "--out-metrics",
        type=Path,
        default=None,
        help="Optional output CSV path for full Earth Engine discovery metrics.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to project_config.yaml.",
    )
    args = parser.parse_args(argv)
    discover_and_validate_lakes(
        out_manifest=args.out_manifest,
        config_path=args.config,
        out_metrics=args.out_metrics,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
