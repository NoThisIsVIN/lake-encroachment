# Project Progress & Agent Sync Guide — Agentic Lake Encroachment Detection

> **Purpose:** Single up-to-date handoff file so any coding agent or teammate can pick up cleanly from the exact current state of this repository without re-reading old chat history.  
> **Last Updated:** 2027-01-02  
> **Course:** 21CSP302L Minor Project (VI Semester)

---

## 1. Project Overview & Core Thesis

**Goal:** Given a lake's coordinates, detect whether its bed has been permanently built over/filled (`construction`) while separating real encroachment from **summer drying** (`seasonal`), **floating weeds / water hyacinth** (`weeds`), and **stable water** (`no_change`).

**Core Architectural Thesis (strict separation of concerns):**
- **The Eyes (Siamese Vision Model — Phase 3):** A dedicated Siamese neural network using a **frozen pretrained Sentinel-2 encoder** (starting with SSL4EO-S12; Prithvi-EO / Clay optional ablations) + lightweight fusion/classification head judges before-and-after `64×64` 10 m multispectral patch pairs.
- **The Manager (Thin MCP Agent — Phase 4):** An LLM agent orchestrates 5 Python tools over MCP (Dockerized), handles non-trivial branching (dynamic cloud-window widening, extra-year persistence checks, optional public-record cross-checking), and writes a reproducible Folium + Streamlit report. LLMs **never** judge raw satellite pixels or scrape Google Earth screenshots.

**Study Design:**
- **Train / Val region:** 23 urban & peri-urban lakes around **Chennai** (`> 5 ha`).
- **Held-Out Test region:** **5 unseen lakes within 200 km of Guntur** `(16.3067, 80.4365)` to prove cross-city generalization early.
- **Excluded:** **Kolleru Lake** (aquaculture fishponds/earthen bunds confuse an urban construction classifier), plus rivers, canals, ash ponds, and wastewater basins.

---

## 2. Phase Status Dashboard

| Phase | Scope | Status | Key Output |
|---|---|---|---|
| **Phase 0** | Setup, GEE ADC auth, `SPEC.md`, `configs/project_config.yaml`, `docs/LABELLING_RUBRIC.md`, scaffold | **COMPLETE** | `925ec33` (`uv run src/gee_auth.py` green) |
| **Phase 1** | 3-lake end-to-end pilot (`2` Chennai train + `1` Guntur test): boundaries, GEE export, patch mining, Streamlit clicker | **COMPLETE** | `12` GeoTIFFs, `40` pilot candidates, `33/33` tests |
| **Phase 2A** | Full 28-lake automated dataset pipeline (`23` Chennai train + `5` Guntur test) | **COMPLETE** | `112` post-monsoon + `84` pre-monsoon GeoTIFFs (`100%` valid), `561` candidates (`469` train / `92` test), re-mined on refined 10 m boundaries + summer seasonal pairs |
| **Phase 2B** | Human verification of 561 candidates + blind dual-annotation Cohen's Kappa on 92 Guntur test patches | **IN PROGRESS (manual)** | Awaiting `data/labels/full_annotator_a.csv` & `full_annotator_b.csv` |
| **Phase 3** | 3 baselines + frozen-encoder Siamese network trained on Chennai, evaluated on 5 unseen Guntur lakes | **NOT STARTED** | Blocked on Phase 2B verified labels |
| **Phase 4** | Dockerized thin MCP server (5 tools + branching), Folium + Streamlit demo, 3-run repeatability & script ablation | **NOT STARTED** | Follows Phase 3 |
| **Phase 5** | Mandatory research paper draft & Major Project handoff (Sentinel-1 + NASA–ISRO NISAR radar) | **NOT STARTED** | Follows Phase 4 |

---

## 3. Mandatory Guardrails & Agent Rules

Every coding agent working in this repository **must** follow these rules (mirroring `SPEC.md` and `configs/project_config.yaml`):

1. **Pinned Earth Engine Collections (NO deprecated APIs):**
   - Optical: `COPERNICUS/S2_SR_HARMONIZED`
   - Cloud masking: `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` (`cs_cdf >= 0.60`)
   - Land cover (auto-mining): `GOOGLE/DYNAMICWORLD/V1`
   - Building presence (auto-mining & baseline): `GOOGLE/Research/open-buildings-temporal/v1` (valid through **2023**)
   - Historical water extent: `JRC/GSW1_4/GlobalSurfaceWater`
   - Embedding baseline (AlphaEarth): `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` (valid **2017–2024**)
   - **Forbidden:** `COPERNICUS/S2` (exact), `QA60`, and `ee.Authenticate()`. Always use `src.gee_auth.initialize_ee()` (local `gcloud` Application Default Credentials).
2. **Locked Spatial Alignment:** Every yearly export for a lake uses a locked bounding box snapped to `10 m` multiples, fixed UTM CRS **`EPSG:32644`**, and **`scale=10`**.
3. **Strict Lake-Level Splits:** Train/validation/test splits are grouped strictly by **`lake_id`**. Never split randomly by patch. Held-out Guntur test lakes are never used in training or tuning.
4. **Pilot-First Discipline:** Validated end-to-end on 3 pilot lakes before scaling to 28 lakes.
5. **Shell & Environment Conventions:**
   - OS/Shell: **Windows PowerShell 5.1** — never use `&&` or `||`; chain with `;` and check `$LASTEXITCODE`.
   - Python / package manager: `uv` (`uv run python -m ...`).
   - Run pytest via **`uv run --extra dev python -m pytest tests/ -v`** (bare `pytest` omits CWD from `sys.path` and fails to import `src`).
   - **Active `.venv` Python version is `3.14.4`** — before Phase 3 PyTorch / `timm` installs, verify wheel availability or pin a dedicated Python 3.11/3.12 env if needed.
6. **Public Repository Privacy Rule:** Never commit personal names, registration numbers, emails, GCP project IDs, OAuth tokens, Drive links, credentials, or local absolute user-profile paths into tracked files.

---

## 4. Completed Work & Commit Log

### Git History (`origin/main`, clean working tree)
| Commit | Summary |
|---|---|
| `925ec33` | Phase 0: `SPEC.md`, `docs/LABELLING_RUBRIC.md`, `configs/project_config.yaml`, `pyproject.toml`, `.gitignore`, `src/gee_auth.py`, package scaffold |
| `35c8b9c` | Removed `README.md` for now (and dropped `readme` field from `pyproject.toml`) |
| `b489d5e` | Phases 1–2: complete 28-lake dataset collection pipeline, boundaries, clicker, Cohen's Kappa, manifests, and 33 passing tests |
| `9018afa` | High-Res Esri Wayback imagery, 6 structured `quality_flags`, `export_flagged_issues.py`, and `PROGRESS.md` |
| `1675090` | Fixed `sys.path` in `app/verify_patches.py` so `streamlit run` resolves `src.*` cleanly |
| `2d44118` | Added 50/50 `"My assigned lakes only"` auto-filter + Keep-Alive Wayback tile pool & background prefetch |
| `eea7394` | Refined 10 m boundaries (`refine_boundaries.py`, `audit_boundaries.py`, 4-layer `lakes_boundaries.gpkg`, `0.0` stair-steps/km) |
| `40cb637` | Re-mined patches on refined boundaries (`entering_clusters` gate, SWIR-backed bidirectional `seasonal`, `--season pre_monsoon` support) |

### File-by-File Inventory
| Path | Purpose | CLI / Usage |
|---|---|---|
| `SPEC.md` | Master technical specification & 4 mandatory guardrails | Reference |
| `configs/project_config.yaml` | Single source of truth for GEE collections, bands, CRS, dates, splits | Loaded by `src/data/config.py` |
| `docs/LABELLING_RUBRIC.md` | 1-page annotation rules, tie-breakers, High-Res Wayback tips, 6 structured `quality_flags`, dual-verification & Cohen's Kappa protocol | Embedded in Streamlit clicker |
| `pyproject.toml` | Project dependencies (`ml`, `agent`, `dev` optional extras) | `uv run ...` |
| `.gitignore` | Blocks `.venv/`, `cache/`, `data/raw/`, `data/patches/`, `*.tif`, `*.npz`, `*.pt`, secrets | Git |
| `src/gee_auth.py` | Reusable Earth Engine initializer via `gcloud` ADC | `uv run src/gee_auth.py` |
| `src/data/config.py` | Config loader enforcing guardrails + `haversine_km()` helper | Imported by pipeline |
| `src/data/discover_lakes.py` | Reproducible OSMnx + JRC GSW + OB + DW discovery & disjointness checker | `uv run python -m src.data.discover_lakes` |
| `src/data/build_boundaries.py` | Fetches OSM + JRC polygons, locks the 10 m UTM grid, writes the 4-layer GeoPackage, grid CSV and Folium map. `--refine-only` rebuilds `core_lake` from local GeoTIFFs with no Earth Engine or network access and never changes a locked grid | `uv run python -m src.data.build_boundaries --refine-only --manifest data/manifests/full_lakes.csv --raw-dir data/raw/full --out-dir data/manifests/full_boundaries` |
| `src/data/refine_boundaries.py` | Pure 10 m refinement: NDWI + Dynamic World water consensus (2+ of 4 years), cut of always-built ground, Douglas-Peucker + Chaikin smoothing | Imported by `build_boundaries.py` |
| `src/data/audit_boundaries.py` | Renders per-lake audit images (4-year Sentinel-2 + Wayback overview) and before/after metrics into gitignored `cache/boundary_audit/` | `uv run python -m src.data.audit_boundaries --boundaries-dir data/manifests/full_boundaries --raw-dir data/raw/full` |
| `src/data/export_imagery.py` | Exports 60-day post-monsoon (`Jan 15–Mar 15`) Cloud Score+ median composites + DW + OB via tiled `ee.data.computePixels` locked to `EPSG:32644` 10 m; auto-widens `±0/±15/±30d` if valid pixels `< 80%`; resumable skip-existing | `uv run python -m src.data.export_imagery --boundaries-dir data/manifests/full_boundaries --out-dir data/raw/full` |
| `src/data/mine_patches.py` | Verifies 4-year pixel alignment, rasterizes `lake_mask`, computes NDWI/NDVI/NDBI, slices `64×64` patches, auto-mines 4-class candidates on `(2019,2021,2023)` & `(2021,2023,2025)`, writes `.npz` + 4-panel Pillow PNGs + Google Earth URLs + `candidates.csv` | `uv run python -m src.data.mine_patches --raw-dir data/raw/full --boundaries-dir data/manifests/full_boundaries --out-dir data/patches/full --stride 48` |
| `src/data/highres_imagery.py` | Official Esri World Imagery Wayback sub-meter tile renderer (`tight`, `context`, `overview` modes with exact `EPSG:3857` `core_lake`/`buffered_roi`/patch overlays and optional `osm_lake`/`jrc_historical` comparison layers, local disk cache in `cache/wayback_tiles/`, offline release fallback) + optional Sentinel-2 False-Color NIR (`B8-B4-B3`) strip renderer | Imported by `app/verify_patches.py` |
| `app/verify_patches.py` | Streamlit human verification clicker: High-Res Esri World Imagery Wayback (`tight`/`context`/`overview`) stacked above Sentinel-2 4-panel preview (+ optional False-Color NIR), 6 structured boundary/quality flags (`quality_flags`) + `Flag & Discard`, 12-column atomic per-annotator CSV save (legacy 11-column compatible), sidebar flagged-issues breakdown & filter, strict blind test-set isolation, rubric expander, direct Google Earth link | `uv run streamlit run app/verify_patches.py` |
| `src/data/compute_kappa.py` | Exact unweighted Cohen's Kappa evaluator across `no_change/seasonal/weeds/construction`, confusion matrix, per-lake agreement, backwards-compatible 11/12-column CSV loading, `quality_flags_a`/`quality_flags_b` in `disagreements.csv`, `flag_summary` & Quality & Boundary Flags Summary table, `>= 0.80` check | `uv run python -m src.data.compute_kappa --annotator-a data/labels/full_annotator_a.csv --annotator-b data/labels/full_annotator_b.csv --split test --out-disagreements data/labels/test_disagreements.csv` |
| `src/data/export_flagged_issues.py` | CLI issue auditor scanning annotator label CSVs (`quality_flags`, tolerating legacy 11-column CSVs) to export `flagged_patches.csv` and severity-ranked per-lake `flagged_lakes_summary.csv` with `recommended_action` | `uv run python -m src.data.export_flagged_issues --labels-dir data/labels --run full --out-dir data/labels/issue_reports` |

### Test Suite Coverage
Run full suite: `uv run --extra dev python -m pytest tests/ -v`
- `tests/test_stage1_boundaries.py` — guardrails, Kolleru/200 km rejections, boundaries & grid lock
- `tests/test_refine_boundaries.py` — refinement rules on synthetic rasters, plus smoothness, area, validity, alignment, layers and zero leakage on the committed 28-lake artifacts
- `tests/test_stage2_export.py` — window widening, 512 px tiling, pilot GeoTIFF alignment/bands/OB cutoff
- `tests/test_stage3_mining.py` — 4-class rules + priority, mismatch rejection, `.npz`/`.png`/CSV checks
- `tests/test_highres_imagery.py` — patch UTM box math, Web Mercator projection, offline fallback & mocked tile rendering (`tight`/`context`/`overview`, failed-tile fallback), False-Color NIR strip, live Wayback cache check
- `tests/test_stage4_clicker.py` — atomic upsert, 12-column `quality_flags` serialization/parsing & legacy 11-column compatibility, `Flag & Discard`, `flagged_only` filter, blind test-mode isolation (labels + flags), `AppTest` smoke tests
- `tests/test_flagged_issues.py` — `compute_kappa.py` 11/12-column & `flag_summary`/`disagreements.csv` verification + `export_flagged_issues.py` multi-annotator merge, per-lake counts, `recommended_action`, and CLI checks
- `tests/test_full_manifest.py` — 28-lake schema, 23 train / 5 test, pilot preservation, exclusions

---

## 5. Verified Data & Artifacts Inventory

### Tracked in Git (`data/manifests/`)
- `data/manifests/pilot_lakes.csv` — 3 lakes (`2` Chennai `train`, `1` Guntur `test`)
- `data/manifests/pilot_boundaries/` — `lakes_boundaries.gpkg`, `lakes_locked_grid.csv`, `lakes_map.html`, `pilot_lakes_map.html`
- `data/manifests/full_lakes.csv` — **28 lakes** (`23` Chennai `train`, `5` Guntur-belt `test`; pairwise-disjoint; zero Kolleru)
- `data/manifests/full_boundaries/` — `lakes_boundaries.gpkg` (`EPSG:32644`), `lakes_locked_grid.csv` (grids unchanged, max `294×313 px`), `lakes_map.html`, `boundary_audit.csv` (28-lake before/after audit). Layers:
  - `osm_lake`: smooth OpenStreetMap shoreline
  - `core_lake`: refined 10 m lakebed, `9.71–302.08 ha`, median `45.83 ha`
  - `jrc_historical`: 30 m reference only. Current rows hold the pre-refinement `OSM ∪ JRC` union (`jrc_source = legacy_osm_union_jrc`), because the raw JRC polygons were never stored; outside `osm_lake` it equals the JRC extent
  - `buffered_roi`: 100 m buffer around `core_lake`
  - **Audit status:** all 28 lakes rendered and inspected on 10 m Sentinel-2 (4 years, RGB + NIR) **and** sub-meter Esri World Imagery Wayback (`0` failed tiles via `src.data.audit_boundaries`), including all 5 Guntur test lakes and the 3 lakes flagged for sub-meter check (Perumbakkam, Somangalam, Pullareddy Cheruvu).
  - `pilot_boundaries/` still holds the older 3-layer, unrefined polygons

### Local Only (gitignored — recreate via pipeline scripts)
- `data/raw/pilot/` — **12/12 GeoTIFFs** (`3 × 4` yrs), `export_summary.csv`
- `data/raw/full/` — **112/112 post-monsoon GeoTIFFs** (`28 × 4` yrs), `export_summary.csv`
  - All `112/112` `status=ok`, **0 widened windows** (all base `01-15..03-15`, `±0d`), **`valid_pixel_fraction = 1.0000`**, S2 scene counts `min=12, median=24, max=51`.
  - OB band finite `[0, 1]` for all `84` files `<= 2023`; `100% NaN` for all `28` `2025` files.
- `data/raw/full_pre_monsoon/` — **84/84 summer GeoTIFFs** (`28 × 3` yrs: `2019, 2021, 2023`), `export_summary.csv`
  - All `84/84` `status=ok`, **0 widened windows** (all base `04-15..06-15`, `±0d`), **`valid_pixel_fraction = 1.0000`**.
- `data/patches/pilot/` — **40** candidates (`construction=19, weeds=9, no_change=7, seasonal=5`), `arrays/` (`.npz`), `previews/` (`2.79 MB`)
- `data/patches/full/` (`--stride 48 --season pre_monsoon`) — **561** candidates, `arrays/` (`106.1 MB`), `previews/` (`38.6 MB`), `candidates.csv`. The `v0.1-dataset` release still holds the older 546-candidate mine; regenerate locally with `export_imagery --season pre_monsoon` + `mine_patches --season pre_monsoon`.

### Full Dataset Candidate Counts (`data/patches/full/candidates.csv`, `--stride 48 --season pre_monsoon`)
| Split | Lakes | `construction` | `weeds` | `seasonal` | `no_change` | Total |
|---|---:|---:|---:|---:|---:|---:|
| `train` (Chennai) | 23 | 16 | 163 | 49 | 241 | **469** |
| `test` (Guntur 200 km) | 5 | 13 | 22 | 18 | 39 | **92** |
| **Total** | **28** | **29** | **185** | **67** | **280** | **561** |
| *Post-monsoon only (refined)* | *28* | *29* | *185* | *27* | *280* | *521* |
| *Before (old boundaries)* | *28* | *209* | *146* | *18* | *173* | *546* |

> **Class-Balance Note:** Adding the `pre_monsoon` summer pass added **40** seasonal refill pairs and lifted `seasonal` from `27` → **`67`** (inside the `60–100` target). `train construction` auto-candidates sit at `16` after filtering out buffer/rim false positives; re-check confirmed human counts after Phase 2B to decide whether extra active peri-urban Chennai lakes or `2017` pairs are needed before Phase 3.

**Auto-tag rules (`mine_patches.py`)**
- `construction`: a cluster of 4+ connected pixels must reach past the outermost shoreline pixel of `core_lake` or `t1` open water. Change confined to the 100 m buffer never counts.
- `seasonal`: 0.4 ha and 5 % of the lakebed in the patch switches between bare bed and clear water, in **either direction** (water -> dry -> refilled, or dry -> water). Dry means low NDWI, low NDVI and bright in SWIR, which rejects turbid shallows, flooded scrub and weeds.
- Near-identical `seasonal` windows (50 %+ overlap, same years) are dropped. Every other window keeps its old `pair_id`: 521 of the 546 old IDs remain and none are new, so existing labels still attach.

### 5 Held-Out Guntur-Belt `test` Lakes (92 candidates total)
| `lake_id` | Name | Dist. from Guntur | Core Area | Locked Grid | `const.` | `weeds` | `seas.` | `no_chg.` | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `guntur_krosuru_cheruvu` | Krosuru Cheruvu (Palnadu, Guntur) | 41.7 km | 145.20 ha | `141×209` | 3 | 6 | 0 | 21 | **30** |
| `guntur_pelluru_lake_ongole` | Pelluru Lake (Ongole) | 104.0 km | 101.02 ha | `119×208` | 0 | 0 | 9 | 12 | **21** |
| `guntur_lakaram_lake` | Lakaram Lake (Khammam) *(pilot)* | 108.5 km | 28.28 ha | `132×110` | 0 | 1 | 9 | 3 | **13** |
| `guntur_miryalaguda_lake` | Hydla Puram Lake (Miryalaguda, Nalgonda) | 111.2 km | 40.68 ha | `91×123` | 2 | 7 | 0 | 3 | **12** |
| `guntur_pullareddy_cheruvu_suryapet` | Pullareddy Cheruvu (Suryapet) | 126.0 km | 45.13 ha | `156×140` | 8 | 8 | 0 | 0 | **16** |

---

## 6. Exact Shared Data Contracts (For Phase 3 & Phase 4)

### 1. Yearly Lake GeoTIFF (`data/raw/<run>/<lake_id>/<year>.tif`)
- **CRS / Grid:** `EPSG:32644`, pixel size `10 m × -10 m`, `nodata=NaN`, dtype `float32`, shape identical across all 4 years `[2019, 2021, 2023, 2025]`.
- **9 Bands (in order, with band descriptions set):**
  1–7: `B2`, `B3`, `B4`, `B8`, `B8A`, `B11`, `B12` (surface reflectance scaled `0..1`)  
  8: `dw_label` (Dynamic World mode over identical window)  
  9: `ob_presence` (Open Buildings 2.5D Temporal for `year <= 2023`; all `NaN` for `2025`)

### 2. Patch Array (`data/patches/<run>/arrays/<pair_id>.npz`)
| Key | Shape | Dtype | Contents |
|---|---|---|---|
| `t1_s2`, `t2_s2` | `(7, 64, 64)` | `float32` | `[B2, B3, B4, B8, B8A, B11, B12]` reflectance |
| `t1_indices`, `t2_indices` | `(3, 64, 64)` | `float32` | `[NDWI, NDVI, NDBI]` |
| `t1_dw`, `t2_dw` | `(64, 64)` | `float32` | Dynamic World class ID |
| `t1_ob`, `t2_ob` | `(64, 64)` | `float32` | Open Buildings presence (`NaN` for `2025`) |
| `lake_mask` | `(64, 64)` | `uint8` | `1`=core lake, `2`=100 m buffer, `0`=outside |

### 3. Candidate Manifest (`data/patches/<run>/candidates.csv` — 24 columns)
`pair_id,lake_id,lake_name,region,split,t1_year,t2_year,t3_year,row_px,col_px,center_lat,center_lon,lake_overlap_frac,auto_class,auto_score,ndwi_loss_frac,ndvi_gain_frac,ob_gain_frac,dw_built_gain_frac,dw_veg_gain_frac,dw_bare_t2_water_t3_frac,array_path,preview_path,google_earth_url`

Pre-monsoon pairs use the same 24 columns with `t1_year == t2_year` and a `pair_id` of `<lake>_<year>_<year>pre_<t3>_r..._c...`. `dw_bare_t2_water_t3_frac` holds the share of lakebed that switched between bare and water, in whichever direction is larger.

### 4. Human Labels (`data/labels/<run>_<annotator>.csv` — 12 columns)
`pair_id,lake_id,split,t1_year,t2_year,t3_year,auto_class,human_label,quality_flags,notes,annotator,timestamp_utc`
- Valid `human_label` values: `no_change`, `seasonal`, `weeds`, `construction`, `discard`.
- Valid `quality_flags` values (semicolon-separated, sorted alphabetically; empty string `""` if none; legacy 11-column CSVs auto-backfilled with `""` on load): `incorrect_boundary`, `incomplete_waterbody_coverage`, `not_a_waterbody`, `pre_existing_buildings`, `cloudy_or_artifact`, `borderline_mud_vs_fill`.
- Blind rule: `annotator_a` and `annotator_b` files are strictly isolated; `app/verify_patches.py` never reads or displays the other annotator's `human_label`, `notes`, or `quality_flags`.

---

## 7. Active Human Verification Handoff (Phase 2B — In Progress)

Currently awaiting manual human labelling (no Earth Engine setup required for `annotator_b`; updated preview-only bundle `patches_for_teammate.zip` with `561` refined + summer patches and `STEPS.txt` shared externally).

- **Blind Test Set (both teammates independently, 92 patches):** all 5 Guntur-belt `test` lakes.
- **Balanced 50/50 Chennai `train` Split (469 patches total):**
  - **`annotator_a` (12 lakes, 237 train patches; 329 total with test):** `chennai_thiruninravur_lake`, `chennai_ambattur_lake`, `chennai_perumbakkam_lake`, `chennai_pakkam_lake`, `chennai_ayanambakkam_lake`, `chennai_ayapakkam_lake`, `chennai_nanmangalam_lake`, `chennai_keelkatalai_lake`, `chennai_narayanapuram_lake`, `chennai_manivakkam_lake`, `chennai_chitlapakkam_lake`, `chennai_araabath_lake`
  - **`annotator_b` (11 lakes, 232 train patches; 324 total with test):** `chennai_korattur_lake`, `chennai_retteri_lake`, `chennai_padur_lake`, `chennai_somangalam_lake`, `chennai_porur_lake`, `chennai_thiruneermalai_lake`, `chennai_mambakkam_lake`, `chennai_madambakkam_lake`, `chennai_sembakkam_lake`, `chennai_avadi_lake`, `chennai_velachery_lake`
- **Next step once both CSVs exist in `data/labels/`:**
  1. Run `uv run python -m src.data.compute_kappa --annotator-a data/labels/full_annotator_a.csv --annotator-b data/labels/full_annotator_b.csv --split test --out-disagreements data/labels/test_disagreements.csv` (target $\kappa \ge 0.80$; exports `quality_flags_a`/`quality_flags_b` alongside disagreements and prints the Quality & Boundary Flags Summary).
  2. Run `uv run python -m src.data.export_flagged_issues --labels-dir data/labels --run full --out-dir data/labels/issue_reports` to audit boundary/coverage/quality flags (`flagged_patches.csv` and `flagged_lakes_summary.csv`).
  3. Jointly adjudicate `test_disagreements.csv` against Google Earth historical imagery into a final gold `data/labels/full_gold_test.csv` + merged `train` labels.

---

## 8. Remaining Roadmap (Phases 3–5 & Major Project)

### Phase 3 — Baselines & Frozen-Encoder Siamese Model (`src/models/`)
Train on verified Chennai `train` lakes (val split strictly by `lake_id`) and evaluate on the **exact same 5 unseen Guntur-belt test lakes**:
1. **Baseline 1 — Water-Index Differencing:** NDWI/NDVI/NDBI thresholds between `t1` and `t2`.
2. **Baseline 2 — Open Buildings 2.5D Temporal:** Presence inside lake boundaries (`<= 2023`).
3. **Baseline 3 — AlphaEarth Satellite Embeddings:** `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` (64-dim, 10 m, `2017–2024`) + shallow Siamese MLP.
4. **Primary Model — Frozen-Encoder Siamese Network:** Twin frozen pretrained Sentinel-2 encoder (**SSL4EO-S12** ResNet/ConvNeXt first; optional **Prithvi-EO** / **Clay** ablations — all required bands `B2,B3,B4,B8,B8A,B11,B12` are already exported!) + lightweight fusion/classification head (or LoRA adapters).
- **Metrics:** Precision, Recall, F1 on `construction`, plus false-alarm rates on `seasonal` and `weeds`.

### Phase 4 — Thin MCP Agent, Demo & Evaluation (`src/agent/`, `app/`)
- Dockerized MCP server exposing 5 tools: `lake_check`, `fetch_images`, `compute_indices`, `run_siamese`, `check_persistence`.
- Non-trivial branching: widen composite window if valid cloud-free pixels `< 80%`, pull extra years on borderline `dry bed vs. filled plot` patches, optional public-record/news cross-check.
- Folium + Streamlit interactive demo ("coordinates in → map & verdict report out").
- Evaluations: **3-run repeatability** per test lake + **Agent vs. Fixed Script** comparison.

### Phase 5 — Paper Draft & Major Project Handoff
- Write mandatory publication draft (dataset + Cohen's Kappa, baseline table, Siamese results, agent repeatability & script ablation, limitations).
- **Major Project continuation:** Dual-radar monsoon fusion (**Sentinel-1 incl. Sentinel-1D + NASA–ISRO NISAR L-band radar**), onset dating, explainability heatmaps, lost water-storage impact, multi-city scaling.

---

## 9. Known Pitfalls & Solved Gotchas

- **Bare `pytest` fails to import `src`:** Always invoke `uv run --extra dev python -m pytest tests/ -v`.
- **Windows PowerShell 5.1 syntax:** Never use `&&` or `||`; use `;` and check `$LASTEXITCODE`. Use here-strings (`@' ... '@ | python -`) for multiline inline Python.
- **OSMnx Overpass rate limits & unnamed AP tanks:** `build_boundaries.py` already uses sticky Overpass mirror failover (`overpass.openstreetmap.fr` → `overpass-api.de` → `maps.mail.ru`) and JRC retry; `cache/` is created by OSMnx and is gitignored.
- **Folium `file://` OSM 403 block:** OpenStreetMap tile servers block local `file://` pages without a `Referer` header. `build_boundaries.py` now defaults all Folium maps to **Esri World Imagery (Satellite)** with **CartoDB Voyager (Streets)** as an optional toggle (both work cleanly over `file://` with no API key).
- **GEE export sizing:** `export_imagery.py` uses tiled `512×512` `ee.data.computePixels` stitched in memory to avoid payload limits and Google Drive batch-export overhead.
- **Temporal cutoffs:** `Open Buildings 2.5D Temporal` stops in **2023** (`2025` band is intentionally all `NaN`); `AlphaEarth` public annual embeddings span **2017–2024**; `Sentinel-2 SR` + `Dynamic World` cover through `2025–2026`.
- **Python 3.14 `.venv` & PyTorch:** Core geospatial/Streamlit deps work cleanly on Python `3.14.4`. When installing `torch`/`timm` for Phase 3, check wheel support first or use a separate Python `3.11`/`3.12` venv if needed.
- **Esri World Imagery Wayback tile cache & date lag:** High-res Wayback tiles are cached locally in gitignored `cache/wayback_tiles/` with built-in offline release fallback (`VERIFY_DISABLE_HIGHRES=1` disables network fetches for fast offline/CI runs). Wayback release dates can slightly lag Sentinel-2 capture dates, so always cross-check Sentinel-2 + Google Earth on borderline patches.
- **Google Drive API quota:** Shared-project `drive.googleapis.com` occasionally returns transient 403 `RATE_LIMIT_EXCEEDED` on rapid bursts; pause ~20 s before retrying.
