# HyperCrop Health Intelligence — Complete Developer Handover Guide

**Repository:** `https://github.com/manavd005/hyperspectral-imaging`  
**Primary Branch:** `main`  
**Target Environment:** Python `>= 3.10` (`3.13.1` verified) + Node.js `>= 18` (`React 19` + `Vite 6` + `Tailwind CSS v4`) + `FastAPI`

This guide enables any developer on a fresh machine to clone, install, reconstruct local datasets, launch the web platform and legacy Streamlit workbench, reproduce the trained Wageningen Potato disease models, run the automated test suite, and continue development safely without needing prior conversation context.

---

## 1. Project Overview

**HyperCrop Health Intelligence** (*Hyperspectral Drone Image Analysis for Crop Health Assessment and Stress Mapping*) is a scientifically guarded agricultural hyperspectral imaging (`HSI`) platform combining a Python scientific core (`src/`), a FastAPI API layer (`backend/main.py`), an interactive React + TypeScript web interface (`frontend/`), a preserved Streamlit dashboard (`app.py`), and supervised machine-learning pipelines (`src/models/`).

### What the Platform Solves
Standard RGB cameras record only three broad visible channels. Hyperspectral imaging captures tens to hundreds of narrow contiguous wavelength bands spanning visible light (`~400–700 nm`) into the near-infrared (`700–1000+ nm`), revealing foliar pigment, red-edge inflection, canopy cover, and optical structure patterns invisible to normal sight. Agricultural HSI tooling frequently fails on three engineering pitfalls that HyperCrop explicitly guards against:
1. Confusing raw digital numbers (`Raw DN`), scaled at-sensor radiance, and calibrated surface reflectance.
2. Applying vegetation indices whose required wavelengths lie outside a sensor's spectral range (for example, substituting NIR bands for 1240 nm SWIR `NDWI`).
3. Mixing neighboring pixels or plots between training and evaluation splits, causing spatial data leakage.

### Critical Distinction Between Datasets & Workflows
HyperCrop hosts **three distinct, non-interchangeable hyperspectral workflows**, each backed by its own dataset and radiometric scale. **There is no single universal cross-crop model:**

| Workflow | Dataset | Sensor & Spectral Range | Radiometry & Ground Truth | Scientific Scope |
|---|---|---|---|---|
| **UAV Field Monitoring** | **UAVINE Korinthos Vineyard** (`doi:10.5281/zenodo.24440224`) | Specim AFX-10 (`224` bands, `397.67–1003.82 nm`, `3 cm` GSD, UTM Zone 34N) | Calibrated scaled at-sensor radiance; no pathology labels | Exploratory aerial RGB/CIR composites, valid-swath masking, optical NDVI canopy-density tiers, `NDVI`/`NDRE`/`GNDVI`/`PRI` maps (`SAVI` and `NDWI` excluded), UTM patch extraction |
| **Grapevine Leaf-Level Explorer** | **Grapevine Leaf POC** (`doi:10.57745/WW7TY7`) | Specim IQ (`512 × 512 × 204` bands, non-uniform `397.32–1003.58 nm`) | Surface reflectance (`Spectralon SRS-40-010`); whole-leaf notes & Dualex meter traits only (`8` approved cubes) | Descriptive technical POC: 5-class conservative vs. 7-class inclusive leaf segmentation, unclipped (`>1.0`) glare detection, `NDVI`/`NDRE`/`GNDVI`/`SAVI`/`PRI` maps (`NDWI` excluded), 204-band pixel/ROI curves |
| **Potato Disease Classification** | **Wageningen UAV Potato** (`doi:10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3`) | `120 × 120 × 20` hyperspectral tiles (`420–970 nm`) | Masked normalized reflectance ratios + YOLO plant bounding boxes (`HLT`, `BLD`, `PVY`) + official spatial folds `0–4` | Supervised spatial-spectral classification of **pre-localized plant bounding boxes** (`Deep MLP` & `Balanced Random Forest`) evaluated on held-out Fold 4 (`1,916` boxes); strictly experimental and domain-specific |

Additionally, an archived legacy dataset (**Wheat Septoria**, `doi:10.57745/WVP0FJ`, `Raw DN`) remains strictly **`NO-GO`** for supervised ML due to unverified coordinates, unverified cross-date leaf identity, uncalibrated `Raw DN`, and absent dated severity labels. A fourth candidate dataset (**Pearl Millet Water-Stress**, `HSI-PearlMillet-WaterStress`) requires gated institutional TiHAN approval, so no water-stress ML classifier has been trained or fabricated.

---

## 2. Complete Project Architecture

### Repository Directory Layout
Raw datasets (`datasets/`, `minor project data/`), build outputs (`frontend/dist/`), dependencies (`node_modules/`, `.venv/`), and `.env` are excluded from Git.

```text
├── .env.example                             # Safe template for dataset path & runtime env vars
├── .gitignore                               # Excludes raw cubes, binaries, node_modules, dist, secrets
├── AGENTS.md                                # Persistent Antigravity project rules & context
├── WEB_APP_README.md                        # Concise web-app launch summary
├── README.md                                # Root repository overview
├── pyproject.toml                           # Python package & pytest configuration (`testpaths=["tests"]`)
├── requirements.txt                         # Full Python dependencies (scientific stack + FastAPI/ML)
├── requirements-lock.txt                    # Pinned Python scientific snapshot (3.13.1 reference)
├── app.py                                   # Preserved 5-section Streamlit workbench
├── backend/
│   ├── __init__.py
│   ├── main.py                              # FastAPI server (12 routes, bounded 1-cube RAM cache)
│   └── requirements.txt                     # FastAPI-specific packages (also listed in root requirements.txt)
├── frontend/
│   ├── index.html                           # Inter / Plus Jakarta Sans / JetBrains Mono font setup
│   ├── package.json                         # React 19, TypeScript 5.7, Vite 6.2, Tailwind CSS v4, Lucide
│   ├── package-lock.json                    # Locked npm dependency tree
│   ├── tsconfig.json                        # Strict TypeScript compiler configuration
│   ├── vite.config.ts                       # Dev proxy forwarding `/api/*` -> `http://127.0.0.1:8000`
│   └── src/
│       ├── App.tsx                          # Root workspace state, ToastProvider, Cmd+K CommandPalette
│       ├── index.css                        # Global typography scale, warm ivory/forest-green tokens, animations
│       ├── api/client.ts                    # Typed fetch client wrapping all 12 backend endpoints
│       ├── types/api.ts                     # TypeScript response/request contracts matching backend schemas
│       ├── components/
│       │   ├── AnimatedMetricValue.tsx      # Initial mount count-up KPI display
│       │   ├── CommandPalette.tsx           # Global Cmd+K / Ctrl+K navigator across pages & datasets
│       │   ├── FullscreenModal.tsx          # Accessible modal shell for charts & zoomable images
│       │   ├── InteractiveImageSelector.tsx # Click-pixel and drag-ROI selector on RGB composites
│       │   ├── Layout.tsx                   # Collapsible forest-green sidebar, header context controls, drawer
│       │   ├── SkeletonLoaders.tsx          # Shimmer skeletons for cubes, indices, and ML views
│       │   ├── SpectralChart.tsx            # Interactive SVG multi-band curve with hover tooltip & fullscreen
│       │   ├── ToastProvider.tsx            # Bottom-right success/warning/error toast notifications
│       │   └── ZoomableImage.tsx            # Hover-expand scientific image viewer with 50–350% zoom
│       └── pages/
│           ├── NewAnalysisWorkflowPage.tsx  # 5-step guided UAVINE / Grapevine pipeline
│           ├── ExperimentalModelsPage.tsx   # "Machine Learning & Disease Detection" (Potato + Water Stress note)
│           ├── OverviewPage.tsx             # Grapevine POC overview, capabilities, Dualex inventory table
│           ├── SampleAnalysisPage.tsx       # RGB, CIR, conservative, inclusive, and blended overlay views
│           ├── VegetationHealthPage.tsx     # NDVI, NDRE, GNDVI, SAVI, PRI heatmaps & stats (NDWI excluded)
│           ├── SpectralExplorerPage.tsx     # Interactive 204-band reflectance & class breakdown explorer
│           ├── SegmentationComparisonPage.tsx # 5-class vs. 7-class quantitative delta breakdown
│           └── FieldMonitoringPage.tsx      # UAVINE aerial strip, canopy tiers, UTM patch spectral explorer
├── models/                                  # Committed trained potato disease artifacts (~3.8 MB total)
│   ├── potato_disease_dl_artifact.joblib    # StandardScaler + Deep MLP (primary) & Balanced Random Forest
│   └── potato_disease_metadata.json         # Split protocol, 20 wavelengths, metrics, confusion matrices
├── scripts/
│   ├── assess_grapevine_quality.py          # CLI runner for Task 7D grapevine quality diagnostics
│   ├── analyze_grapevine_leaf_spectra.py    # CLI runner for Task 7E conservative leaf analysis
│   ├── analyze_grapevine_inclusive_leaf_spectra.py # CLI runner for Task 7E-R2 inclusive extension
│   ├── reconstruct_dataset.py               # CLI to reconstruct & verify official Wheat Septoria archives
│   └── train_potato_disease_model.py        # CLI reproducing `models/potato_disease_*` from fold tiles
├── src/
│   ├── data/                                # `HyperspectralCube`, GeoTIFF/ENVI loaders, validators, wavelengths
│   ├── preprocessing/                       # Quality inspection, bad bands, spectral-only SavGol, scaling
│   ├── vegetation/                          # Nearest-band selector, NDVI/NDRE/GNDVI/SAVI/PRI/NDWI, masking
│   ├── features/                            # Stats, non-uniform derivatives, REIP, FeatureMatrix, train-only PCA
│   ├── datasets/                            # Grapevine POC, inclusive/conservative masks, annotation, UAVINE, Wheat Septoria
│   └── models/                              # `potato_disease.py` (126-D box features, Deep MLP, Balanced RF, inference)
├── tests/                                   # 30+ pytest modules covering core HSI, datasets, API, and ML
├── docs/                                    # Architecture, setup, scientific methodology, audits & this handover
├── reports/                                 # Task 7D–9A Grapevine audit reports, figures, and final academic report
└── diagnostics/                             # Task 6.x Wheat Septoria historical audit reports
```

### Runtime Application Data Flow
1. **Browser (`React` at `http://127.0.0.1:5173`)**: Issues typed fetch calls to `/api/...` via `frontend/src/api/client.ts`. Vite proxies `/api/*` in development to `http://127.0.0.1:8000`.
2. **FastAPI Server (`backend/main.py`)**: Validates request parameters via Pydantic, enforces a **1-cube bounded LRU RAM cache** (`_CUBE_CACHE`) for Grapevine and a **1-flight cache** (`_UAV_ANALYSIS_CACHE`) for UAVINE memory-mapped cubes so a standard laptop never runs out of RAM.
3. **Scientific Core (`src/`)**: Authenticates MD5 digests (`grapevine.py`), runs conservative/inclusive leaf segmentation (`grapevine_dashboard.py`), extracts NDVI/NDRE/GNDVI/SAVI/PRI maps & stats (`vegetation/`), processes UAVINE UTM bounds (`uav_field.py`), or loads pre-trained `StandardScaler + MLPClassifier / RandomForestClassifier` pipelines (`src/models/potato_disease.py`).
4. **Serialization & Visualization**: FastAPI renders compact base64 PNG data URLs (`RGB`, `CIR`, masks, overlays, index heatmaps, Fold 4 box overlays) alongside numeric JSON payloads, which React renders interactively with zoom modals and SVG spectral charts.

---

## 3. Environment Setup and Installation (Fresh Machine)

### Prerequisites
- **Python:** `>= 3.10` (tested and verified on Python `3.13.1` on macOS Monterey and Windows)
- **Node.js & npm:** Node.js `>= 18` (`v20+` LTS recommended) with `npm`
- **Git:** Standard Git CLI
- **Disk Space:** ~`5 GB` free minimum to host the 3 local POC datasets (`grapevine_poc` ~`1.6 GB`, `uav_field_poc` ~`2.6 GB`, `potato_disease_poc` ~`566 MB`); `~200 MB` without raw datasets.
- **OS Notes:**
  - Modern `rasterio>=1.4.0` installs binary wheels cleanly on macOS (`arm64`/`x86_64`), Linux, and Windows.
  - On macOS or restricted shells where `~/.matplotlib` is read-only or slow to initialize, export `MPLCONFIGDIR=/tmp/mpl_cache` before running Python/uvicorn/pytest.

### 1. Clone and Create Python Virtual Environment
```bash
git clone https://github.com/manavd005/hyperspectral-imaging.git
cd hyperspectral-imaging

python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```
*(Optional pinned scientific baseline from macOS reference: `pip install -r requirements-lock.txt` followed by `pip install -r backend/requirements.txt`.)*

### 2. Configure Optional Environment Overrides
```bash
cp .env.example .env
```
Edit `.env` (never committed) or export shell variables only if your datasets live outside `./datasets/`.

### 3. Install Frontend Dependencies
```bash
cd frontend
npm install
cd ..
```

### 4. Launch Backend & Frontend Locally
Open **two terminals** at the repository root:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```bash
source .venv/bin/activate
MPLCONFIGDIR=/tmp/mpl_cache python3 -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
Verify backend health in a browser or terminal:
```bash
curl http://127.0.0.1:8000/api/health
```
Expected JSON starts with `{"status": "ok", "dataset_doi": "10.57745/WW7TY7", ...}`.

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`):**
```bash
cd frontend
npm run dev
```
Open **`http://127.0.0.1:5173/`** in your browser.

To verify a production frontend bundle:
```bash
cd frontend
npm run build
```

**Optional — Legacy Streamlit Workbench:**
```bash
MPLCONFIGDIR=/tmp/mpl_cache streamlit run app.py
```

---

## 4. Dataset Acquisition and Setup Guide

Raw hyperspectral cubes are intentionally excluded from Git. All three active datasets plus one gated reference dataset are documented below. **If a dataset directory is missing locally, the rest of the platform and tests continue working**, while endpoints for that specific dataset report unavailable (`available: false` or `404` on cube requests).

### A. Grapevine Hyperspectral Leaf POC
- **Official Source & DOI:** Recherche Data Gouv — `https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/WW7TY7` (Paper DOI: `10.1038/s41597-023-02642-w`)
- **License:** Etalab Open License 2.0 / CC BY 4.0
- **Size:** `~1.59 GiB` across 8 reflectance cubes (`213,909,504` bytes per `.dat`, `2,007` bytes per `.hdr`)
- **Required Directory Structure (`datasets/grapevine_poc/`, or `HYPERCROP_GRAPEVINE_DIR`):**
  ```text
  datasets/grapevine_poc/
  ├── 2020-09-10_003/results/REFLECTANCE_2020-09-10_003.{dat,hdr}   # Fdga1 (Gamay, Couffouleux, Flavescence dorée)
  ├── 2020-09-10_013/results/REFLECTANCE_2020-09-10_013.{dat,hdr}   # Okga1 (Gamay, Couffouleux, Healthy)
  ├── 2020-09-10_018/results/REFLECTANCE_2020-09-10_018.{dat,hdr}   # Noga1 (Gamay, Couffouleux, Water stress)
  ├── 2020-09-10_028/results/REFLECTANCE_2020-09-10_028.{dat,hdr}   # Fdfe1 (Fer, Couffouleux, Flavescence dorée)
  ├── 2020-09-10_038/results/REFLECTANCE_2020-09-10_038.{dat,hdr}   # Okfe1 (Fer, Couffouleux, Healthy)
  ├── 2020-09-10_043/results/REFLECTANCE_2020-09-10_043.{dat,hdr}   # Nofe1 (Fer, Couffouleux, Water stress)
  ├── 2020-09-10_075/results/REFLECTANCE_2020-09-10_075.{dat,hdr}   # Fdga11 (Gamay, Rabastens, Flavescence dorée)
  └── 2020-09-10_084/results/REFLECTANCE_2020-09-10_084.{dat,hdr}   # Okga6 (Gamay, Rabastens, Healthy)
  ```
- **MD5 Authentication Checksums (enforced automatically by `verify_and_load_grapevine_reflectance_cube()`):**
  - All 8 `.hdr` files share MD5 `7e9fe596a897d9986c435046cbb214a1` (`hdr_bytes=2007`).
  - `.dat` MD5 digests (`dat_bytes=213909504`):
    - `2020-09-10_003` (`Fdga1`, file IDs `153217`/`153218`): `f4c84548a5245700a84a41a1ad68982d`
    - `2020-09-10_013` (`Okga1`, file IDs `153374`/`153375`): `367888dc8c8a3ebc925019948e1561be`
    - `2020-09-10_018` (`Noga1`, file IDs `153582`/`153583`): `8f2fd8f0612fa24cdfe1b17686a0ef04`
    - `2020-09-10_028` (`Fdfe1`, file IDs `153473`/`153474`): `410279e2d80b6cc14a988127fab0942b`
    - `2020-09-10_038` (`Okfe1`, file IDs `153740`/`153741`): `e7144ae54a2fbff91b5580f5be4f46cf`
    - `2020-09-10_043` (`Nofe1`, file IDs `153810`/`153811`): `41327e7739196d14545ea14ff7aa2f6e`
    - `2020-09-10_075` (`Fdga11`, file IDs `154285`/`154286`): `7f27b76612307d29c8fff7a4075ea690`
    - `2020-09-10_084` (`Okga6`, file IDs `154498`/`154499`): `be6bddcf061628d2132bb7e40480b968`
- **Acquisition:** Download the 8 folder archives or exact `REFLECTANCE_2020-09-10_*.dat/.hdr` pairs from Dataverse (`doi:10.57745/WW7TY7`) and place them in the directory tree above. You can verify them via `python3 -m scripts.assess_grapevine_quality`.
- **When Missing:** `/api/samples` returns `available_locally: false` and `available_sample_ids: []`; selecting a missing cube returns `HTTP 404`.

### B. UAVINE Hyperspectral Field Dataset
- **Official Source & DOI:** Zenodo `10.5281/zenodo.24440224` (`https://doi.org/10.5281/zenodo.24440224`) and GitHub repository `https://github.com/aelsaer/uavine`
- **License:** `CC-BY-4.0` (Zenodo dataset) / `BSD-3-Clause` (UAVINE code)
- **Selected Flight Line ID:** `korinthos_flight_2_line11_2023-rect` (`2594 × 2444 × 224` `uint16` BIL, UTM Zone 34N)
- **Size:** `~2.6 GiB` (`korinthos_flight_2_line11_2023-rect.dat` is `2,840,201,728` bytes; `.hdr` is `6,936` bytes; `.txt` nav telemetry is `135,730` bytes; `GNSS.zip` is `165,795` bytes). Download the Day 2 flight-line files rather than the full 7 km² multi-line collection.
- **Required Directory Structure (`datasets/uav_field_poc/`, or `HYPERCROP_UAV_DIR`):**
  ```text
  datasets/uav_field_poc/
  ├── GNSS.zip                                                   # Optional original archive
  ├── gnss/GNSS/... ("GNSS points.txt" inside)                   # Ground GNSS reference coordinates
  └── HS_images-Day2/
      ├── korinthos_flight_2_line11_2023-rect.dat                # ~2.84 GB ENVI binary strip
      ├── korinthos_flight_2_line11_2023-rect.hdr                # Geospatial UTM + 224 wavelength metadata
      └── korinthos_flight_2_line11_2023-rect.txt                # Navigation track altitude/heading log
  ```
- **Checksums:** Zenodo provides MD5 checksums on the record page per file. `UavFlightEntry` in `src/datasets/uav_field.py` exposes `verify_uav_file_crc32()` and `expected_dat_crc32: Optional[int] = None` (no hardcoded CRC32 constant is bundled in code; header/binary size validation runs automatically on load).
- **When Missing:** `/api/uav/flights` returns `available: false` and `flights: []`. `Field Monitoring` and the UAV track in `New Analysis` display clear missing-dataset guidance without crashing.

### C. Wageningen UAV Potato Disease Dataset
- **Official Source & DOI:** 4TU.ResearchData — `https://doi.org/10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3`
- **License:** `CC BY-NC 4.0`
- **Selected Subset Used:** `band_subset_20b_tiles` (`120 × 120 × 20` `.npz` hyperspectral tiles covering 20 calibrated bands `[420, 440, 500, 510, 531, 550, 570, 670, 672, 680, 690, 695, 700, 708, 710, 770, 800, 850, 900, 970] nm`), paired with official `labels/` (YOLO plant boxes), `marker_mask/`, and `uncertain_mask/`.
- **Subset Protocol:** `1,100` stratified tiles across all 5 official spatial cross-validation folds (`220` tiles/fold: Folds `0–2` train = `660` tiles, Fold `3` val = `220` tiles, Fold `4` test = `220` tiles; total `9,631` extracted plant boxes).
- **Size:** Extracted 1,100-tile 20-band POC subset is `~566 MB` on disk (downloading the full `6,203`-tile hyperspectral/RGB archives from 4TU requires substantial multi-gigabyte storage).
- **Required Directory Structure (`datasets/potato_disease_poc/`, or `HYPERCROP_POTATO_DIR`):**
  ```text
  datasets/potato_disease_poc/
  ├── band_subset_20b_tiles/{0,1,2,3,4}/<tile_id>.npz   # Key `im` shape (120, 120, 20)
  ├── labels/{0,1,2,3,4}/<tile_id>.txt                # YOLO boxes: `<cls_id> <xc> <yc> <w> <h>`
  ├── marker_mask/{0,1,2,3,4}/<tile_id>.png           # Non-zero pixels masked out
  └── uncertain_mask/{0,1,2,3,4}/<tile_id>.png        # Non-zero pixels masked out
  ```
- **When Missing:** Pre-trained `models/potato_disease_dl_artifact.joblib` + `models/potato_disease_metadata.json` are committed directly in Git, so **all evaluation tables, confusion matrices, and model comparisons still display immediately**. Only live Fold 4 tile selection and inference (`POST /api/experimental/potato/predict`) require `datasets/potato_disease_poc/` (otherwise returning `available: false` and `HTTP 404` on prediction).

### D. Pearl Millet Water-Stress Reference Dataset (Gated)
- **Official Repository:** `https://github.com/sankaraug/HSI-PearlMillet-WaterStress`
- **Sensor & Classes:** Resonon Pika-L UAV HSI (`282` bands, `400–1000 nm`); documented classes `Well-Watered (WW)`, `Water-Stressed Day 12 (WS1)`, and `Water-Stressed Day 18 (WS2)`.
- **Access Status:** The GitHub repo contains benchmark scripts/documentation only; raw hyperspectral cubes require institutional registration and approval through IIT Hyderabad TiHAN (`https://tihan.iith.ac.in/TiAND.html`).
- **Implementation Status:** **No supervised water-stress model has been trained or fabricated.** Crop water-stress screening uses hyperspectral vegetation indices (`NDVI`, `PRI`, etc.) and spectral curves, while the UI documents the TiHAN provenance gap clearly.

### E. Archived Legacy Wheat Septoria Dataset (Optional)
- **Official Source & DOI:** `doi:10.57745/WVP0FJ` (~`111 GB` across 6 historical dates).
- **Reconstruction CLI:** Use `python3 -m scripts.reconstruct_dataset --list` (see [docs/DATASET_RECONSTRUCTION.md](DATASET_RECONSTRUCTION.md)). Preserved read-only as an archived negative scientific audit (`NO-GO` for disease ML).

---

## 5. ML Model Reproduction Guide (Potato Disease Classification)

Implemented cleanly in [`src/models/potato_disease.py`](../src/models/potato_disease.py) and executed via [`scripts/train_potato_disease_model.py`](../scripts/train_potato_disease_model.py).

### Pipeline Specification
1. **Input Cubes & Masking:** Loads `120 × 120 × 20` `.npz` tiles (`im` key). `marker_mask` and `uncertain_mask` PNGs are resized with `PIL.Image.Resampling.NEAREST`; pixels where either mask `!= 0`, non-finite values, or all-zero vectors are excluded (`valid_pixel_count >= 9` required per box). Values are normalized by `/ 5000.0`.
2. **YOLO Box Extraction:** Reads `<class_id> <xc> <yc> <w> <h>` labels for `0: HLT`, `1: BLD` (Bacterial Blackleg), and `2: PVY` (Potato Virus Y).
3. **126-Dimensional Feature Vector per Plant Box:**
   - Per-band statistics across valid box pixels (`5 × 20 = 100` features): `median`, `mean`, L2-normalized `shape`, `IQR (Q75 - Q25)`, `std`.
   - Narrowband spectral indices (`8` indices × `{mean, std, q75}` = `24` features): `NDVI (800, 670)`, `NDRE (800, 708)`, `GNDVI (800, 550)`, `PRI (531, 570)`, `WBI (900 / 970)`, `CTR1 (695 / 420)`, `CRI_RE (1/510 - 1/700)`, `red_edge_slope ((710 - 680)/30)`.
   - Spatial-vegetation summary (`2` features): `veg_fraction (NDVI > 0.35)` and normalized bounding-box area `(bw * bh)`.
4. **Strict Spatial Split Protocol (Zero Tile/Plot Overlap):**
   - **Train (`Folds 0, 1, 2`):** `660` tiles (`5,796` boxes: `5,034` HLT, `368` BLD, `394` PVY)
   - **Validation (`Fold 3`):** `220` tiles (`1,919` boxes: `1,658` HLT, `125` BLD, `136` PVY)
   - **Held-Out Test (`Fold 4`):** `220` tiles (`1,916` boxes: `1,643` HLT, `133` BLD, `140` PVY)
5. **Training & Class Balancing (Train Split Only):**
   - **Primary Deep MLP:** Train split (`Folds 0–2`) rebalanced using deterministic seed `42` (subsampling majority `HLT` to `4×` minority max and upsampling `BLD`/`PVY` to half `target_hlt`; validation Fold 3 and test Fold 4 remain completely unresampled). Pipeline: `StandardScaler` -> `MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation="relu", solver="adam", alpha=1e-2, learning_rate_init=1e-3, max_iter=120, early_stopping=True, n_iter_no_change=12, random_state=42)`.
   - **Comparison Baseline (Balanced Random Forest):** `StandardScaler` -> `RandomForestClassifier(n_estimators=200, max_depth=18, class_weight="balanced", random_state=42)` fit on full unresampled train Folds `0–2`.

### Verified Held-Out Fold 4 Results (`1,916` Plant Bounding Boxes)

| Metric | Primary Deep MLP | Balanced Random Forest |
|---|---:|---:|
| **Overall Accuracy** | **89.87%** | **91.44%** |
| **Balanced Accuracy** | **79.84%** | **72.88%** |
| **Macro F1-Score** | **0.7500** | **0.7543** |
| **Weighted F1-Score** | **0.9040** | **0.9117** |
| Per-Class F1 (`HLT` / `BLD` / `PVY`) | `0.9456` / `0.6020` / `0.7025` | `0.9542` / `0.6111` / `0.6977` |

*(Validation Fold 3 Deep MLP: `88.28%` accuracy, `77.74%` balanced accuracy, `0.7155` macro F1; Balanced RF: `90.93%` accuracy, `68.95%` balanced accuracy, `0.7255` macro F1.)*

> [!IMPORTANT]
> These metrics measure **plant-level classification accuracy over pre-localized, human-annotated YOLO bounding boxes** inside `120×120×20` tiles. This system is **not** an end-to-end YOLO box proposal detector and should not be reported as full-field object detection accuracy.

### Reproduce Training & Inference
```bash
# Retrain models from datasets/potato_disease_poc/ and regenerate artifacts under models/
python3 -m scripts.train_potato_disease_model
```
Saved outputs:
- `models/potato_disease_dl_artifact.joblib` (~`3.8 MB`)
- `models/potato_disease_metadata.json` (`~6 KB`)

Programmatic inference:
```python
from src.models.potato_disease import predict_potato_tile_boxes
result = predict_potato_tile_boxes(tile_id="5463", fold="4", model_choice="primary_mlp")
print(result["tile_accuracy"], len(result["boxes"]))
```

---

## 6. FastAPI API Reference (`backend/main.py`)

All routes accept JSON / query parameters and run on `http://127.0.0.1:8000` (CORS enabled for `localhost`/`127.0.0.1`).

| Method | Path | Purpose | Key Query / Body Parameters | Error Behavior |
|---|---|---|---|---|
| `GET` | `/api/health` | Service status, Grapevine POC availability, cached sample | None | `200 OK` |
| `GET` | `/api/samples` | Lists all 8 Grapevine samples, local readiness, Dualex metadata | None | `200 OK` |
| `GET` | `/api/samples/{sample_id}/metadata` | MD5 hashes, dimensions, calibration formula, Dualex values | Path: `sample_id` | `404` if unknown/missing; `422` if corrupt |
| `GET` | `/api/samples/{sample_id}/visualizations` | Base64 PNGs for RGB, CIR, conservative mask, inclusive mask, overlay | Query: `tolerance_nm` (`5.0–30.0`, default `20.0`) | `404` / `422` |
| `GET` | `/api/samples/{sample_id}/indices` | Maps & statistics for `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI` (`NDWI` omitted) | Query: `tolerance_nm` (`20.0`), `savi_l` (`0.1–1.0`, `0.5`), `scope` (`inclusive_leaf` \| `conservative_leaf` \| `full_scene`) | `404` / `422` |
| `GET` | `/api/samples/{sample_id}/segmentation` | Conservative (5-class) vs. inclusive (7-class) counts & deltas | Query: `tolerance_nm` (`20.0`) | `404` / `422` |
| `POST` | `/api/samples/{sample_id}/spectrum` | 204-band unclipped reflectance stats & class composition | JSON: `mode` (`single_pixel` \| `region`), `col`/`row` or `col_start`/`col_end`/`row_start`/`row_end` | `400` out-of-bounds, `422` schema error |
| `GET` | `/api/uav/flights` | Discovers local UAVINE strips & GNSS points | None | `200 OK` (`available: false` if empty) |
| `GET` | `/api/uav/flights/{flight_id}/analysis` | UAV RGB, CIR, NDVI canopy tiers, 4 ratio maps, UTM extent | Query: `tolerance_nm` (`5.0–30.0`, default `20.0`) | `404` if missing; `422` if invalid HDR |
| `POST` | `/api/uav/flights/{flight_id}/region` | Regional UTM bounds, index stats, tiers, and 224-band curve | JSON: `UavRegionRequest` (`single_pixel` or `region`) | `400` if empty/out-of-swath; `422` validation |
| `GET` | `/api/experimental/status` | Pearl Millet blocker info + Potato model metadata & up to 50 Fold 4 tiles | None | `200 OK` |
| `POST` | `/api/experimental/potato/predict` | Runs `primary_mlp` or `baseline_rf` inference on a Fold 4 tile | JSON: `{"tile_id": "5463", "fold": "4", "model_choice": "primary_mlp"}` | `404` missing dataset/model; `400` invalid box/tile |

Example Fold 4 prediction request:
```bash
curl -X POST http://127.0.0.1:8000/api/experimental/potato/predict \
  -H "Content-Type: application/json" \
  -d '{"tile_id": "5463", "fold": "4", "model_choice": "primary_mlp"}'
```

---

## 7. Frontend Architecture & Development Guide

- **Navigation Structure (`frontend/src/components/Layout.tsx` & `types/api.ts`):**
  - **Primary Workspaces:** `New Analysis` (`new_analysis`), `Machine Learning & Disease Detection` (`experimental`).
  - **Research Explorer:** `Overview` (`overview`), `Sample Analysis` (`analysis`), `Vegetation Health` (`vegetation`), `Spectral Explorer` (`spectral`), `Segmentation Comparison` (`segmentation`), `Field Monitoring` (`field`).
- **Interactive Features:**
  - **Command Palette (`Cmd+K` / `Ctrl+K`):** Quick keyboard search across all 8 views, all 8 Grapevine cubes, and UAV flight lines.
  - **Collapsible Sidebar:** Persisted in `localStorage` (`hypercrop_sidebar_collapsed`), responsive desktop rail (`92px` vs `336px`) and mobile drawer.
  - **Zoomable Images & Expandable Charts:** `ZoomableImage` supports `50%–350%` modal zoom; `SpectralChart` renders a 900×460 SVG plot with floating cursor readout tooltip and fullscreen expand modal.
  - **Real Toasts & Skeletons:** `ToastProvider` displays notifications only for real API completions/errors; `SkeletonLoaders` cover loading states cleanly.
- **Adding a New Frontend Page:**
  1. Add the route ID union value to `NavPageId` in `frontend/src/types/api.ts`.
  2. Create `frontend/src/pages/<MyNewPage>.tsx` using `.surface-card` and standard typography tokens from `index.css`.
  3. Register the navigation entry in `Layout.tsx`, add it to `CommandPalette.tsx`, and render it in `App.tsx`.

---

## 8. Testing and Verification Guide

### Full Python Regression Suite
Tests use synthetic in-memory fixtures and `tmp_path` cubes so they pass even when raw datasets are not downloaded:
```bash
MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra
```

### Targeted Component Suites
```bash
# Backend API, UAVINE, Potato ML, and Grapevine dashboard tests
MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra \
  tests/test_potato_disease_model.py \
  tests/test_web_backend.py \
  tests/test_uav_field.py \
  tests/test_grapevine_dashboard.py
```

### Frontend Type-Check & Build
```bash
cd frontend
npm run build
```

### Latest Verified State (`Task 10J`)
- **Python Full Suite:** `208 passed` via `MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra` (executed cleanly after final dependency/config updates; exact count/output reported in synchronization log).
- **Frontend Production Build:** `tsc -b && vite build` passes cleanly (`0` errors).
- **Workflow & Inference Verification:** `FastAPI TestClient` verified Grapevine `Fdga1` pipeline, UAVINE `korinthos_flight_2_line11_2023-rect` swath/ROI extraction, and Potato Fold 4 Tile `5463` inference (`0.9167` tile box accuracy).

---

## 9. Troubleshooting

| Issue | Likely Cause | Resolution |
|---|---|---|
| `Cannot reach FastAPI backend on http://127.0.0.1:8000` | Uvicorn server not started or wrong port | Start `uvicorn backend.main:app --host 127.0.0.1 --port 8000` before Vite, and check `vite.config.ts` proxy |
| `404` on `/api/samples/{id}/*` or `0/8 Ready` | Missing `datasets/grapevine_poc/` or wrong directory level | Ensure `REFLECTANCE_*.dat/.hdr` sit inside `datasets/grapevine_poc/<dir>/results/` or set `HYPERCROP_GRAPEVINE_DIR` |
| `Field Monitoring` shows no UAV flights | Missing `.hdr`/`.dat` pair in `datasets/uav_field_poc/` | Place `korinthos_flight_2_line11_2023-rect.{dat,hdr,txt}` under `datasets/uav_field_poc/HS_images-Day2/` or set `HYPERCROP_UAV_DIR` |
| Matplotlib font cache slow/warnings on macOS | Unwritable `~/.matplotlib` inside sandbox/restricted shell | Always prefix Python commands with `MPLCONFIGDIR=/tmp/mpl_cache` |
| `uvicorn` or `vite` address already in use | Previous background process still bound to `:8000` or `:5173` | Find & stop existing listener (`lsof -i :8000` / `lsof -i :5173`) or pick another port |
| High RAM pressure on 8 GB laptops | Switching multiple heavy datasets simultaneously | Backend enforces 1-cube / 1-flight LRU eviction automatically (`gc.collect()`); keep default cache policy |
| Missing Potato Fold 4 inference tiles | `models/` artifacts load, but `datasets/potato_disease_poc/` absent | Download `band_subset_20b_tiles`, `labels`, `marker_mask`, `uncertain_mask` from `doi:10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3` |

---

## 10. Current Status & Roadmap

### Completed
- Verified ENVI/GeoTIFF ingestion, quality diagnostics, spectral-only Savitzky-Golay smoothing, and wavelength-aware vegetation indexing (`src/`).
- Grapevine 8-cube MD5-authenticated POC pipeline: 5-class conservative vs. 7-class inclusive leaf segmentation, unclipped glare isolation, and manual polygon annotation protocol + rasterizer (`Tasks 7A–7F-R4`).
- UAVINE Korinthos aerial field monitoring with memory-mapped swath masking, optical NDVI canopy tiers, and UTM ROI extraction (`Task 10C`).
- 5-step guided `New Analysis` workflow (`Task 10D`).
- Trained Wageningen Potato Deep MLP & Balanced Random Forest models with Fold 4 inference UI (`Task 10F` / `10H`).
- React 19 + Tailwind CSS v4 frontend redesign (`Cmd+K`, collapsible sidebar, zoomable images, expandable SVG charts, toast/skeleton states) (`Tasks 10A–10I`) + preserved Streamlit UI (`app.py`).

### Not Implemented / Intentionally Excluded
- Pearl Millet supervised water-stress classifier (blocked on institutional TiHAN dataset approval).
- End-to-end YOLO box proposal model (classification currently operates on pre-localized labelled bounding boxes).
- Cross-crop or cross-domain disease transfer learning (Potato models apply strictly to 20-band Wageningen tiles; Grapevine POC & UAVINE remain non-diagnostic).
- Execution of human polygon annotation study (`Task 7F` protocol & blank templates prepared; human labeling pending).

### Safe Future Work
1. Complete human leaf-boundary polygon annotation across the 31 prepared templates in `reports/grapevine_task_7f_annotation_protocol/` and compute IoU/F1 mask agreement.
2. Acquire institutional Pearl Millet HSI access from IIT Hyderabad TiHAN and build a group-split water-stress model.
3. Add a PyTorch CNN/YOLO spatial-spectral detector benchmark if GPU/CUDA and `torch`/`ultralytics` are introduced.

---

## 11. Developer Contribution Guide

1. **Create a feature branch:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/your-feature-name
   ```
2. **Run baseline verification before coding:**
   ```bash
   MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra
   cd frontend && npm run build && cd ..
   ```
3. **Follow scientific & repo guardrails:**
   - Never commit raw cubes (`.dat`, `.hyspex`, `.bil`, `.npz`, `.zip`), `datasets/`, `minor project data/`, `node_modules/`, `frontend/dist/`, or `.env` files.
   - Always verify `git ls-files datasets/` returns empty before committing.
   - Keep dataset splits group/tile/fold-aware to avoid spatial leakage, preserve raw radiometric provenance, and add self-contained `tmp_path` or synthetic regression tests under `tests/`.
4. **Commit & push cleanly:**
   ```bash
   git status --short
   git diff --cached --check
   git commit -m "feat: describe your verified change"
   git push origin feat/your-feature-name
   ```
