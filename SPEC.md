# Technical Specification — Agentic Lake Encroachment Detection

- **Course:** 21CSP302L Minor Project (VI Semester, 2026–27 Even); extended in Major Project
- **SDG:** Environment and Green Ecosystem

---

## 1. Core Architectural Thesis

Separate **pixel-level change classification** from **workflow orchestration and reporting**:
- **Vision Model (Siamese Network):** Judges before-and-after 10 m multispectral Sentinel-2 patch pairs across 4 classes (`no_change`, `seasonal`, `weeds`, `construction`).
- **Thin MCP Agent:** Takes lake coordinates, dynamically orchestrates 5 Python tools (handling cloud coverage fallback, persistence checks, and optional public-record verification), and generates a reproducible Folium + Streamlit verdict report.

LLMs are **never** asked to judge raw satellite pixels or scrape Google Earth screenshots (consistent with ThinkGeo findings and Google Earth ToS).

---

## 2. Mandatory Implementation Guardrails

Every script and pipeline module in this repository **must** enforce these four rules:

1. **Pin Current Earth Engine Collections:**
   - Optical imagery: `COPERNICUS/S2_SR_HARMONIZED`
   - Cloud masking: `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` (band `cs_cdf`, threshold `>= 0.60`)
   - Land cover (auto-mining): `GOOGLE/DYNAMICWORLD/V1`
   - Building presence (auto-mining & baseline): `GOOGLE/Research/open-buildings-temporal/v1`
   - Historical water reference: `JRC/GSW1_4/GlobalSurfaceWater`
   - Embedding baseline (AlphaEarth): `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`
   - **Forbidden:** Deprecated `COPERNICUS/S2` and `QA60` cloud masks.

2. **Lock Spatial Alignment:**
   - Every yearly export for a given lake must use a **locked bounding box**, a **fixed UTM CRS** (`EPSG:32644` — UTM Zone 44N, covering Chennai and the entire 200 km Guntur belt from 78°E to 84°E), and **`scale=10`** (10 m/pixel).
   - Pixel `(x, y)` in year $t_1$ must map to the exact same ground coordinate as pixel `(x, y)` in year $t_2$.

3. **Enforce Lake-Level Splits in Code:**
   - Train, validation, and test splits are grouped strictly by **`lake_id`**—never random patch splitting.
   - Held-out Guntur test lakes are locked in `data/manifests/` before model training and never appear in training or hyperparameter tuning.

4. **Test on 3 Lakes First:**
   - Verify GEE authentication, aligned chip export, candidate auto-mining, and the Streamlit verification clicker end-to-end on **3 pilot lakes** before scaling to 25–30 lakes.

---

## 3. Geographic Scope & Study Design

- **Training / Validation Region:** Urban & peri-urban lakes around **Chennai** (`> ~5 ha`), sourced from the 1st Census of Water Bodies (India) and open Chennai inventories (e.g., Neer Vazhvu).
- **Held-Out Test Region:** **5 unseen lakes within a 200 km radius of Guntur** (e.g., Vijayawada, Amaravati, Mangalagiri, Tenali, Eluru, Ongole, Khammam, Nalgonda), verifying cross-city generalization early.
- **Explicit Exclusion:** **Kolleru Lake** (~100 km NE of Guntur) is excluded from the urban construction training set because most encroachments there are aquaculture fishponds and earthen bunds rather than concrete buildings (may be kept only as an isolated stress test).

---

## 4. Data & Preprocessing Specification

- **Composite Strategy:** 60-day post-monsoon median composite per year (**Jan 15 – Mar 15**), masked using Cloud Score+ (`cs_cdf >= 0.60`), avoiding monsoon-shift and single-date cloud noise.
- **Exported Sentinel-2 Bands:** `B2` (Blue), `B3` (Green), `B4` (Red), `B8` (NIR), `B8A` (Narrow NIR), `B11` (SWIR1), `B12` (SWIR2).
  - Supports NDWI `(B3-B8)/(B3+B8)`, NDVI `(B8-B4)/(B8+B4)`, NDBI `(B11-B8)/(B11+B8)` *and* keeps compatibility across SSL4EO-S12, Prithvi-EO, and Clay without re-exporting.
- **Lake Boundaries:** `core_lake` starts from the smooth OpenStreetMap water polygon (`osmnx`) and is refined with a 10 m multi-year water consensus (Sentinel-2 NDWI + Dynamic World) from the locked GeoTIFFs. `JRC/GSW1_4/GlobalSurfaceWater` (30 m) is kept as a reference layer and as supporting evidence, never as geometry. A consistent **100 m shoreline buffer** captures edge encroachment cleanly at 10 m resolution.
- **Patch Grid:** `64 × 64` pixels (`640 m × 640 m` at 10 m/pixel), non-overlapping or controlled stride per lake.
- **Temporal Cutoffs:**
  - `Open Buildings 2.5D Temporal` covers **2016–2023** → auto-mining rules using Open Buildings target `t1 -> t2 -> t3` triplets inside 2018–2023 (e.g., `2019 -> 2021 -> 2023`).
  - `AlphaEarth Satellite Embedding V1` covers **2017–2024**.
  - `Sentinel-2 SR Harmonized` + `Dynamic World V1` run through **2025–2026** for live inference and recent candidate mining.

---

## 5. Target Classes (4-Class Taxonomy)

| ID | Class Name | Short Definition |
|---|---|---|
| `0` | `no_change` | Stable open water across `t1`, `t2`, and `t3` |
| `1` | `seasonal` | Water in `t1` shifting to dry bare lakebed in `t2` and refilling in `t3`, or the reverse: dry bare lakebed in `t1` refilling in `t2` |
| `2` | `weeds` | Water in `t1` shifting to floating/emergent vegetation (e.g., water hyacinth, high NDVI) with no built structures |
| `3` | `construction` | Water in `t1` permanently converted to filled land, plots, roads, or buildings persisting across `>= 2` consecutive years |

Full annotation rules and edge cases are documented in [`docs/LABELLING_RUBRIC.md`](docs/LABELLING_RUBRIC.md).

---

## 6. Models, Baselines & Evaluation

All systems are evaluated on the exact same **5 unseen Guntur-belt test lakes** (100% independently dual-verified by both teammates; report **Cohen's Kappa**):

1. **Baseline 1 — Water-Index Thresholding:** NDWI/NDVI/NDBI differencing between `t1` and `t2`.
2. **Baseline 2 — Open Buildings 2.5D Temporal:** Building presence inside lake boundaries (years `<= 2023`).
3. **Baseline 3 — AlphaEarth Satellite Embeddings:** `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` (64-dim, 10 m, 2017–2024) + shallow Siamese MLP.
4. **Primary Model — Frozen-Encoder Siamese Network:** Twin frozen pretrained Sentinel-2 encoder (starting with **SSL4EO-S12**, with Prithvi-EO / Clay as optional ablations) + lightweight fusion/classification head (or LoRA adapters).

**Primary Metrics:**
- Precision, Recall, and F1 on `construction`.
- False-alarm rates on `seasonal` and `weeds` classes.
- **Agent Evaluation:** 3-run repeatability per test lake + direct comparison against a fixed-order deterministic script.

---

## 7. Thin MCP Agent Specification (Minor Project Scope)

Packaged as a Dockerized MCP server exposing 5 tools:
1. `lake_check(lat, lon)` — confirm water body and fetch refined boundary + 100 m buffer.
2. `fetch_images(lake_id, years, window)` — fetch Cloud Score+ masked post-monsoon composites and return valid-pixel coverage %.
3. `compute_indices(stack)` — compute NDWI, NDVI, NDBI layers.
4. `run_siamese(t1_patches, t2_patches)` — classify patches across the 4 classes with confidence scores.
5. `check_persistence(lake_id, patch_ids, extra_years)` — verify multi-year persistence on flagged or borderline patches.

**Non-Trivial Branching Decisions:**
- If valid cloud-free pixel coverage `< 80%`, dynamically widen the composite date window (e.g., `±15` to `±30` days) before rejecting a year.
- On borderline `dry bed vs. filled plot` predictions, pull additional years to confirm persistence.
- Optionally cross-check high-confidence encroachment verdicts against public lake records or news reports.

---

## 8. Major Project Handoff (Out of Scope for Minor)

- Dual-radar monsoon fusion: **Sentinel-1 (incl. Sentinel-1D)** + **NASA–ISRO NISAR** (12-day L-band radar).
- Full yearly onset dating, explainability heatmaps, lost water-storage volume estimation, and multi-city scaling.
