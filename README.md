# Agentic Lake Encroachment Detection

**Course:** 21CSP302L Minor Project (VI Semester)

Detects permanent urban lake encroachment from multi-year Sentinel-2 imagery while separating real construction from seasonal drying, floating weeds (water hyacinth), and dry lakebeds. Uses a frozen-encoder **Siamese neural network** for pixel-level classification and a **thin MCP agent** for orchestration, cloud fallback, persistence verification, and reporting.

## Quickstart (Phase 0 Verification)

Confirm Google Earth Engine connects using your stored `gcloud` Application Default Credentials:

```powershell
uv run src/gee_auth.py
```

Expected output:
```text
OK: Earth Engine successfully initialized (Project: <your-gcp-project-id>)
```

## Project Layout

```text
.
├── SPEC.md                       # Technical spec & 4 mandatory guardrails
├── configs/
│   └── project_config.yaml       # Single source of truth for GEE collections, bands, CRS, splits
├── docs/
│   └── LABELLING_RUBRIC.md       # 1-page Week-1 annotation & Cohen's Kappa protocol
├── src/
│   ├── gee_auth.py               # Reusable Earth Engine ADC initializer
│   ├── data/                     # Phase 1–2: lake boundaries, GEE export, patch mining
│   ├── models/                   # Phase 3: baselines & frozen-encoder Siamese network
│   └── agent/                    # Phase 4: thin MCP server tools & orchestration
├── app/                          # Phase 1 (clicker) & Phase 4 (Folium + Streamlit demo)
├── data/
│   ├── manifests/                # Lake lists & locked train/test split tables (tracked)
│   ├── raw/                      # Exported yearly GeoTIFF stacks (gitignored)
│   ├── patches/                  # 64x64 paired patches & preview PNGs (gitignored)
│   └── labels/                   # Verified human labels & dual-annotation tables
└── tests/                        # Alignment & lake-level split leak tests
```

## Roadmap

- [x] **Phase 0:** Earth Engine auth, `SPEC.md`, `docs/LABELLING_RUBRIC.md`, config & repo scaffold
- [ ] **Phase 1:** 3-lake end-to-end pilot (export → `64×64` candidate mining → Streamlit clicker)
- [ ] **Phase 2:** Scale to 25–30 lakes (Chennai train, 5 locked Guntur test lakes) + Cohen's Kappa
- [ ] **Phase 3:** Baselines (NDWI diff, Open Buildings, AlphaEarth) + frozen-encoder Siamese model
- [ ] **Phase 4:** Dockerized thin MCP agent + Folium/Streamlit demo + repeatability & script ablation
- [ ] **Phase 5:** Mandatory research paper draft
