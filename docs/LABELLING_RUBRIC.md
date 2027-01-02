# 1-Page Labelling Rubric — Lake Encroachment Dataset

**Annotators:** Annotator A & Annotator B (2 teammates)  
**Patch Size:** `64 × 64` Sentinel-2 pixels (`640 m × 640 m` at 10 m/pixel)  
**Verification Tool:** Streamlit clicker (displays High-Res Esri World Imagery Wayback stacked above 10 m Sentinel-2 `t1`/`t2` RGB, NDWI difference, optional False-Color NIR, and a direct Google Earth historical imagery link)

---

## 1. Class Definitions & Decision Rules

| Label | What to Look For in `t1 -> t2` (+ Google Earth History) | Confirm Only If... |
|---|---|---|
| **`0` — `no_change`** | Open dark-blue/teal water stays open water; minor shoreline ripples (`< 1–2` pixels) or slight color/turbidity shift only. | Water covers essentially the same footprint in `t1`, `t2`, and `t3`. |
| **`1` — `seasonal`** | Open water in `t1` shrinks to smooth brown/tan/grey mud or cracked dry lakebed in `t2`, with **no** straight road lines, rectangular plots, earth-moving tracks, or roofs. | Water returns in `t3` (or another post-monsoon year) in Sentinel-2 / Google Earth history. |
| | **Refill counts too:** a smooth dry bed in `t1` that becomes open water in `t2` is the same seasonal cycle seen in reverse. | The dry area is inside `core_lake` and becomes open water, not green weeds. |
| **`2` — `weeds`** | Open water in `t1` turns bright/patchy green (water hyacinth or marsh grass; high NDVI, low NDWI) in `t2` with soft organic edges. | **No** buildings, paved roads, or dumped soil platforms are visible underneath in Google Earth high-res imagery. |
| **`3` — `construction`** | Open water (or lakebed edge) in `t1` converts to bright white/grey/terracotta roofs, rectangular plot layouts, sharp linear roads/bunds, or raised flat soil-fill platforms. | **(a)** Change persists across **at least 2 consecutive post-monsoon years**, **AND** **(b)** high-res Google Earth historical imagery confirms visible structures, roads, plotted layouts, or active landfill/dumping. |
| **`discard`** | Heavy clouds/haze/shadows obscuring the patch, obvious alignment glitches, pure non-lake urban blocks completely outside the lakebed, or aquaculture fishponds/earthen bunds (e.g., Kolleru-type conversions). | Patch cannot be reliably assigned to classes `0–3`. |

---

## 2. Tie-Breaker & Edge-Case Rules

1. **Mixed-Class Priority Order:** A `640 m × 640 m` tile can contain more than one phenomenon. Assign the **highest-priority class present inside the lake boundary**:
   > `construction` **>** `weeds` **>** `seasonal` **>** `no_change`
   *(Example: if one corner of the lakebed is being actively filled/built over and another corner has weeds, label it **`construction`**.)*
2. **Dry Lakebed vs. Fresh Soil Fill (`seasonal` vs. `construction`):**
   - Look at **geometry & persistence**: natural drying follows smooth curved elevation contours and refills in wetter years; soil dumping has sharp straight edges, truck access tracks, bright uniform fill material, and stays raised across `>= 2` years.
   - If still genuinely ambiguous after checking Google Earth historical imagery, mark **`discard`** rather than guessing.
3. **Existing Pre-`t1` Buildings:** If a building already existed on the shoreline *before* `t1` and did not expand into the lake between `t1` and `t2`, that is **`no_change`** (not new construction).
4. **Minimum Footprint:** Ignore single isolated bright pixels (1–2 pixels can be boats, noise, or sensor glare). For `construction`, look for a clear multi-pixel footprint (`>= 4` pixels / `~400 m²`) confirmed in Google Earth.

---

## 3. Using High-Res Esri World Imagery Wayback (Above Sentinel-2)

- **`Tight Patch` (`+150 m`) & `Wider Context` (`+350 m`):** Use `Tight Patch` to inspect roofs, roads, and soil-fill edges inside the yellow `640 × 640 m` patch box across `t1 | t2 | t3`; switch to `Wider Context` to see surrounding shoreline access roads and urban growth.
- **`Whole Lake Overview`:** Switch to `Whole Lake Overview` whenever the cyan `core_lake` polygon looks cut off or shifted—it displays the full lake with the cyan boundary and orange `100 m` buffer so missing coverage or misaligned boundaries stand out immediately.
- **Compare boundaries:** Cyan is always the refined 10 m `core_lake`, the only outline to label against. Tick **smooth OSM shoreline** (pink) or **historical 30 m JRC extent** (purple) to see them side by side. JRC is a blocky reference only; its steps crossing houses are expected and are not a boundary error.
- **Cross-Check Dates & Sources:** Wayback release dates can slightly lag Sentinel-2 `Jan 15–Mar 15` capture dates. Always cross-check Wayback against the Sentinel-2 strip below (plus optional False-Color NIR where weeds glow bright red) and open **Google Earth** whenever a patch is borderline.

---

## 4. Structured Quality & Boundary Flags (`quality_flags`)

Check any applicable boxes **before** clicking a label button (or use **`Flag & Discard`** for a 1-click discard with flags). Flags are saved in `quality_flags` without changing the 5 core `human_label` values (`0–3`, `discard`).

| Flag ID (`quality_flags`) | Meaning / When to Check |
|---|---|
| `incorrect_boundary` | Cyan lake polygon is wrong or shifted (includes land outside lake or cuts through water) |
| `incomplete_waterbody_coverage` | No full waterbody coverage (boundary misses part of the lake) |
| `not_a_waterbody` | Not actually a lake (urban block, fishpond/aquaculture, dry field) |
| `pre_existing_buildings` | Buildings already existed before `t1` (not new encroachment) |
| `cloudy_or_artifact` | Clouds, haze, shadow, or imagery glitch |
| `borderline_mud_vs_fill` | Hard to separate dry mud vs. dumped soil (needs joint review / extra years) |

---

## 5. Dual-Annotation & Quality Control Protocol

1. **Calibration (Pilot — 3 Lakes):** Both teammates label the first 30 pilot patches together to align on edge cases and refine any unclear wording in this rubric.
2. **Training Lakes (Chennai):** Auto-mined candidates are verified via the Streamlit clicker (splitting the workload is fine once calibrated, flagging uncertain patches for joint review).
3. **Held-Out Test Lakes (5 Unseen Guntur-Belt Lakes — Strictly Independent):**
   - Both teammates verify **100% of test-lake patches independently** without seeing each other's labels.
   - Compute and record **Cohen's Kappa ($\kappa$)** across the 4 classes before adjudicating disagreements (target **$\kappa \ge 0.80$**).
   - Resolve remaining disagreements jointly against Google Earth historical imagery to produce the final gold test labels.
4. **No Automated GUI Scraping:** Never use scripts or browser automation to screenshot Google Earth or auto-label ground truth; only use the clickable Google Earth link for human visual confirmation.
