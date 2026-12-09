# HyperCrop Health Intelligence — Complete Project Technical Summary & Academic Report Reference

> **Purpose of This Document:** This self-contained technical reference is derived directly from a source-code, dataset, model-artifact, and Git repository audit of **HyperCrop Health Intelligence** at Git commit `1850e5f519abacacf13ae59027837df6c6566b2e` (`main`). It is designed for direct use when authoring the formal B.Tech Minor Project academic report. All claims distinguish strictly between implemented/verified behavior, historical documented audits, blocked/unavailable datasets, and future scope.

---

## 1. Project Title and Student Details

- **Project Title:** **HyperCrop Health Intelligence** — *Hyperspectral Drone Image Analysis for Crop Health Assessment and Stress Mapping*
- **Repository:** `https://github.com/manavd005/hyperspectral-imaging` (`branch: main`, verified `HEAD = 1850e5f519abacacf13ae59027837df6c6566b2e`)
- **Primary GitHub Author:** `manavd005` (`manavdhorajiya1465@gmail.com`)
- **Student / Academic Submission Details:** `[Verify & Insert: Student Name(s), Roll Number(s), Department, Institution, Supervisor/Guide Name, Academic Year]` *(not hardcoded inside repository files; `reports/final_project_report/FINAL_MINOR_PROJECT_REPORT.docx` uses placeholder certificate/declaration fields per Task 9A audit)*

---

## 2. Executive Summary

**HyperCrop Health Intelligence** is a scientifically guarded, end-to-end software and machine-learning platform for agricultural hyperspectral imaging (`HSI`). Built iteratively across Tasks `1–10J`, it bridges low-level hyperspectral binary ingestion (`ENVI .hdr/.dat/.hyspex`, `GeoTIFF`), rigorous radiometric/quality governance, dynamic wavelength-aware spectral indexing, non-destructive signal preprocessing, conservative and inclusive leaf segmentation, spatial-spectral ML disease classification, and an interactive **React 19 + FastAPI** web application alongside a preserved **Streamlit** workbench (`app.py`).

A core engineering principle of this project is **epistemic and scientific honesty**: rather than forcing uncalibrated or misregistered data into misleading accuracies, the codebase enforces verifiable domain gates across five distinct real/synthetic datasets:
1. **Synthetic 7-Band Cube (`sample_data/`, `64×64×7`, `450–800 nm`)**: Validates software ingestion, band indexing, masking, feature alignment, and leakage-free PCA execution.
2. **Wheat Septoria (`doi:10.57745/WVP0FJ`, `VNIR` + `SWIR`)**: Evaluated across 6 acquisitions (`~111 GB` total) and audited **`NO-GO`** for supervised disease ML due to uncalibrated `Raw DN`, unverified crop offsets (`PARTIALLY_VERIFIED`), unverified cross-date leaf tracking (`0/276`), and absent pixel/dated symptom ground truth.
3. **Grapevine Leaf Technical POC (`doi:10.57745/WW7TY7`, `8` Specim IQ reflectance cubes, `512×512×204`, `397.32–1003.58 nm`)**: MD5-authenticated exploratory POC featuring dual 5-class conservative and 7-class inclusive leaf segmentation, post-morphological `NaN`/`Inf` protection (`Task 7E-R2-R3`), five wavelength-validated indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`), interactive 204-band curves, and a hardened 31-region manual polygon annotation protocol (`Tasks 7F–7F-R4`).
4. **UAVINE Korinthos Vineyard Aerial Swath (`doi:10.5281/zenodo.24440224`, `2594×2444×224`, `397.67–1003.82 nm`, `3 cm` GSD, UTM Zone 34N)**: Memory-mapped `uint16` BIL at-sensor radiance strip (`1,553,277` valid swath pixels, `24.50%` coverage) supporting RGB/CIR visualization, optical NDVI canopy-density tiers, 4 valid radiance-ratio indices (`SAVI` and `NDWI` omitted), and interactive UTM patch extraction.
5. **Wageningen UAV Potato Disease (`doi:10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3`, `1,100` tiles `120×120×20`, `420–970 nm`)**: Trained **Deep MLP (`126→256→128→64→3`)** and **Balanced Random Forest (`200` trees, depth `18`)** classifiers over masked, pre-localized YOLO plant bounding boxes (`HLT`, `BLD`, `PVY`) across zero-overlap spatial folds (`0–2` train, `3` val, `4` held-out test). On `1,916` Fold 4 boxes, Deep MLP achieved **`89.87%`** accuracy / **`79.84%`** balanced accuracy / **`0.7500`** macro F1, while Balanced Random Forest achieved **`91.44%`** accuracy / **`72.88%`** balanced accuracy / **`0.7543`** macro F1.
6. **Pearl Millet Water-Stress (`HSI-PearlMillet-WaterStress`, `282` bands)**: Investigated cleanly and documented as access-gated (IIT Hyderabad TiHAN registration required); zero water-stress ML classifier was fabricated or trained.

At the current verified baseline (`1850e5f`), all **`208` automated Python tests (`pytest -ra`)** pass, the **`frontend` React + TypeScript bundle (`tsc -b && vite build`)** builds cleanly in `~3s`, and all datasets remain strictly excluded from Git (`git ls-files datasets/` empty) while trained Potato ML artifacts (`3.8 MB`) are published in `models/`.

---

## 3. Project Background

Precision agriculture increasingly uses UAV-borne and proximal hyperspectral sensors to observe biochemical and structural crop traits before overt visual necrosis appears. Conventional red-green-blue (`RGB`) imaging integrates light into just three broad bands (`~450 nm`, `~550 nm`, `~650 nm`), discarding fine reflectance absorption and inflection features—such as the steep chlorophyll red-edge transition (`680–750 nm`) or xanthophyll-cycle shifts near `531 nm`. Multispectral drones improve on RGB (`4–7` discrete filters), whereas **imaging spectroscopy (hyperspectral imaging)** records tens to hundreds of contiguous spectral channels per pixel, creating a 3D `(height, width, bands)` hypercube.

Despite rapid adoption of deep learning on hyperspectral imagery in academic literature, real-world agricultural HSI deployments frequently suffer from severe methodological flaws:
- Mixing digital numbers (`Raw DN`), scaled at-sensor radiance, and calibrated surface reflectance without unit tracking.
- Computing vegetation indices using fixed array indices (e.g., `cube[:, :, 50]`) that silently break across sensors with non-uniform or differing wavelength spacings.
- Splitting randomly sampled pixels from the same leaf or image into training and test sets, causing dramatic accuracy inflation via spatial autocorrelation leakage.
- Applying surface-soil or SWIR formulas outside physical sensor coverage.

HyperCrop Health Intelligence was engineered from the ground up to build both an interactive exploratory platform and a rigorous scientific verification harness that exposes rather than hides these failure modes.

---

## 4. Problem Statement

Agricultural researchers and software pipelines face four coupled challenges when analyzing crop hyperspectral datasets across proximal and UAV domains:
1. **Sensor Heterogeneity:** Data cubes arrive in diverse encodings (`float32` GeoTIFF, single-band TIFF stacks, ENVI `.hdr`/`.dat`/`.hyspex` in `BIL`/`BIP`/`BSQ` byte orders, compressed `.npz` subsets), non-uniform wavelength spacings, and gigabyte-scale volumes that crash naive in-memory array loaders on consumer laptops.
2. **Radiometric & Spectral Invalidity:** Uncalibrated `Raw DN`, unclipped specular highlights (`reflectance > 1.0`), non-finite edge channels, zero-padded orthorectified borders, and missing SWIR channels (`>1004 nm`) invalidate naive NDVI thresholding and fixed-formula index pipelines.
3. **Dataset Governance & Ground-Truth Ambiguity:** Public datasets frequently combine sample-level treatment tags with unaligned ROI coordinate CSVs, lack pixel-level lesion ground truth, or restrict raw downloads via institutional portals.
4. **Need for Domain-Accessible Interactive Analysis:** Domain scientists and demonstrators need a clean visual interface allowing guided workflow execution, spatial masking inspection, ROI-level spectral exploration, and reproducible ML inference without writing ad-hoc scripts for every cube.

---

## 5. Motivation

- **Bridging Rigorous Remote Sensing and Modern Web Engineering:** Existing Python scripts are inaccessible to non-programmer agronomists, while generic dashboards conceal radiometric provenance and scientific caveats.
- **Preventing "Accuracy Illusion" in Plant Pathology ML:** Early audit work on Wheat Septoria (`Tasks 6.1–6.5`) proved that subtle tray drift (`~2.5% Raw DN`) and unaligned crop offsets could have created false high-accuracy classifiers if left unchecked. Promoting scientifically valid governance motivated building explicit `VerificationStatus`, leakage-free splits, and clean separation between non-diagnostic screening (`Grapevine POC`, `UAVINE`) and genuine spatial-fold ML (`Wageningen Potato`).
- **Practical Usability on Standard Hardware:** Enforcing memory-mapped ENVI slicing (`np.memmap`) and a bounded 1-cube / 1-flight LRU server cache enables responsive laptop exploration of `~2.84 GB` aerial UAV strips alongside `512×512×204` reflectance cubes.

---

## 6. Project Objectives

1. Design a standardized, non-destructive Python HSI framework built around a `(height, width, bands)` `HyperspectralCube` abstraction preserving wavelength arrays, CRS metadata, and radiometric status.
2. Implement multi-axis quality inspection, bad-band masking, spectral-only `axis=2` Savitzky-Golay smoothing, and mathematically honest scaling (`NormalizationMethod` separated from physical reflectance).
3. Implement wavelength-driven spectral vegetation indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`) with explicit `UNAVAILABLE` safeguards when channels lie out of spectral bounds or radiometric scale forbids them.
4. Develop conservative (`{0..4}`) and multi-cue inclusive (`{0..6}`) leaf segmentation pipelines for Grapevine cubes with post-morphological `NaN`/`Inf` protection and a validated manual polygon annotation schema (`Tasks 7E–7F-R4`).
5. Support large-scale aerial UAV field monitoring (`UAVINE`) with memory-mapped zero-padded swath masking, UTM coordinate bounds, optical NDVI tiers, and interactive region spectrum extraction.
6. Implement leakage-free feature engineering, train-only `LeakageFreePCATransformer`, and an evaluated spatial-fold supervised potato disease classifier (`Deep MLP` vs. `Balanced Random Forest`) over pre-localized plant bounding boxes.
7. Build a production-grade local web application (**FastAPI** + **React 19** + **Tailwind CSS v4**) featuring a 5-step Guided Workflow, Research Explorer, ML Inference viewer, `Cmd+K` Command Palette, fullscreen zoomable visualizations, and comprehensive automated regression testing (`pytest`).

---

## 7. Scope of the Project

### Included Within Implemented Scope
- Standardized ingestion of `GeoTIFF`, spectral TIFF stacks, ENVI `.hdr/.dat/.hyspex` (`BIL`/`BIP`/`BSQ`), and `120×120×20` `.npz` tiles.
- Strict rejection of non-spectral RGB previews (`.jpg`, `.png`, `.bmp`, `.gif`) as spectral inputs.
- Non-destructive spectral quality checks, `axis=2` smoothing, wavelength lookup, 6 core vegetation indices, morphology cleanup, feature extraction, and train-only PCA.
- Complete multi-date integrity and geometric coordinate audit framework for Wheat Septoria (`NO-GO` preserved).
- Complete analytical and visualization stack for the 8-cube Grapevine POC, including blinded 31-region polygon annotation preparation (blank JSON templates, mask-free RGB/CIR panels, geometry validator, and unit-tested rasterizer).
- Aerial UAV swath monitoring for Korinthos Flight Line 11 (`UAVINE`) with UTM Zone 34N bounds.
- Supervised Wageningen Potato box classification (`HLT`, `BLD`, `PVY`) trained cleanly across official Folds `0–2`, tuned on `Fold 3`, and evaluated on held-out `Fold 4`, serialized to `models/`.
- Dual web/workbench interfaces: primary React + FastAPI web application (`frontend/` + `backend/`) and preserved Streamlit app (`app.py`).

### Explicitly Outside Current Scope (Not Claimed Implemented)
- Supervised disease classification on the 8-cube Grapevine POC, Wheat Septoria (`NO-GO`), or UAVINE radiance flight strip.
- End-to-end YOLO spatial bounding-box object detection (potato classification operates on pre-localized labelled bounding boxes).
- Supervised Pearl Millet water-stress classification (blocked pending institutional IIT-H TiHAN access).
- Full 7 km² multi-line UAV mosaic stitching or atmospheric Empirical Line reflectance conversion on `UAVINE`.
- Completed human polygon labeling across the 31 blank Grapevine templates (`Task 7F` prepared tooling/protocol only).

---

## 8. Hyperspectral Imaging Fundamentals

Hyperspectral imaging unifies imaging and spectroscopy by collecting a contiguous reflectance/radiance spectrum at every `(row, col)` spatial coordinate across $B$ spectral channels centered at wavelengths $\lambda = [\lambda_0, \lambda_1, \dots, \lambda_{B-1}]$.

1. **Physical Quantities — Crucial Distinction:**
   - **Raw Digital Number (`Raw DN`):** Uncalibrated integer detector counts (`uint16`), biased by dark current, sensor gain, integration time, and solar/lamp irradiance geometry. *Cannot* be compared linearly across acquisitions or fed into reflectance constants.
   - **At-Sensor Radiance ($L_\lambda$):** Radiometrically calibrated radiant flux per unit area, solid angle, and wavelength (e.g., UAVINE scaled radiance `(mW/cm^2*str*um)*1000`). Supports normalized ratios (e.g., `(NIR - RED)/(NIR + RED)`), *provided illumination bias cancels approximately*, but invalidates additive constants tuned on `[0, 1]` reflectance (such as SAVI `L=0.5`).
   - **Surface Reflectance ($R_\lambda$):** Dimensionless ratio calibrated against known dark ($I_d$) and white Spectralon ($I_0$) references:
     $$R(\lambda) = \frac{I(\lambda) - I_d(\lambda)}{I_0(\lambda) - I_d(\lambda)} \cdot R_{\text{panel}}(\lambda)$$
     Specular leaf ridges can physically exceed `1.0` (`has_gt_one = True`), which HyperCrop intentionally preserves unclipped.

2. **Key Crop Spectral Regions Covered (`~400–1004 nm` VNIR + `964–2494 nm` SWIR):**
   - **Blue (`~450 nm`) & Red (`~665–680 nm`) Absorption:** Strong chlorophyll $a/b$ electronic absorption yields low green-leaf reflectance.
   - **Green Peak (`~531–570 nm`):** Higher reflectance around `550 nm`; narrowband shifts between `531 nm` and `569–570 nm` track xanthophyll cycle photoprotection (`PRI`).
   - **Red-Edge Inflection (`680–750 nm`):** Sharp transition between chlorophyll absorption and spongy mesophyll cellular scattering; chlorophyll decline shifts this inflection blueward and reduces red-edge slope.
   - **Near-Infrared (NIR) Plateau (`750–1000 nm`):** High reflectance (`~0.4–0.6+`) driven by internal leaf cellular structure and water-air interfaces.
   - **Shortwave Infrared (SWIR, `1100–2500 nm`):** Liquid water absorption bands (e.g., `~1240 nm` used in Gao `NDWI`, `1450 nm`, `1940 nm`). Absent on `397–1004 nm` Specim IQ / AFX-10 sensors.

3. **Interleave Layouts (`ENVI`):**
   - `BIL` (Band-Interleaved-by-Line): stored `(lines, bands, samples)` -> transposed cleanly to `(lines, samples, bands)`.
   - `BIP` (Band-Interleaved-by-Pixel): stored directly as `(lines, samples, bands)`.
   - `BSQ` (Band-Sequential): stored `(bands, lines, samples)` -> transposed cleanly to `(lines, samples, bands)`.

---

## 9. Overall System Architecture

HyperCrop is organized cleanly into four decoupled architectural layers: (1) Presentation (`React` + `Streamlit`), (2) API Orchestration & Memory Guard (`FastAPI`), (3) Core Scientific & ML Engines (`src/`), and (4) Local Data / Serialized Models / Audit Reports.

```mermaid
flowchart TB
    subgraph ClientLayer["Client & Presentation Layer"]
        ReactUI["React 19 + TypeScript UI (Vite :5173)"]
        StreamlitUI["Preserved Streamlit Workbench (app.py :8501)"]
    end

    subgraph APILayer["FastAPI Service Layer (backend/main.py :8000)"]
        Router["12 REST Endpoints (/api/health, /samples, /uav, /experimental)"]
        MemGuard["Bounded Single-Cube & Single-Flight LRU Cache + PNG Encoder"]
    end

    subgraph CoreModules["Scientific & ML Core (src/)"]
        DataMod["src/data/ (HyperspectralCube, ENVI/TIFF Loaders, Validators)"]
        PreMod["src/preprocessing/ (Inspection, Quality, Bad Bands, SavGol, Scaling)"]
        VegMod["src/vegetation/ (Wavelength Lookup, 6 Indices, Morphology Masking)"]
        FeatMod["src/features/ (Non-uniform Derivatives, REIP, FeatureMatrix, PCA)"]
        DsMod["src/datasets/ (Grapevine POC/7E/7E-R2/7F, UAVINE, Wheat Septoria)"]
        MLMod["src/models/potato_disease.py (126-D Features, MLP & RF Inference)"]
    end

    subgraph StorageLayer["Local Storage & Artifacts"]
        RawData["Excluded Local Datasets (datasets/ & minor project data/)"]
        Models["Committed Artifacts (models/potato_disease_dl_artifact.joblib & .json)"]
        Tests["32 Automated test_*.py Modules (208 Passing Tests)"]
    end

    ReactUI -->|"HTTP/JSON (/api proxy)"| Router
    Router --> MemGuard
    MemGuard --> DsMod
    MemGuard --> VegMod
    MemGuard --> MLMod
    StreamlitUI --> DataMod
    StreamlitUI --> PreMod
    StreamlitUI --> VegMod
    StreamlitUI --> FeatMod
    StreamlitUI --> DsMod
    DsMod --> DataMod
    DsMod --> VegMod
    DsMod --> RawData
    MLMod --> Models
    MLMod --> RawData
    Tests -.->|"Validates all src/ & backend/ contracts"| CoreModules
    Tests -.->|"Validates REST routes"| Router
```

**Architecture Explanation:** The React UI communicates exclusively through Vite's `/api` proxy to `backend/main.py`, which wraps validated Python pipelines in `src/` without duplicating mathematical logic. Memory safety on standard laptops is enforced by `_CUBE_CACHE` (max 1 Grapevine cube, `~204 MiB`) and `_UAV_ANALYSIS_CACHE` (max 1 flight analysis bundle) with explicit `gc.collect()` on eviction. The original Streamlit `app.py` directly imports `src/` packages in-process and remains functional independently.

---

## 10. Technology Stack

| Layer | Technology / Library | Verified Version / Requirement | Purpose in HyperCrop |
|---|---|---|---|
| **Language** | Python | `>= 3.10` (`3.13.1` verified) | Core scientific computing, ML, ENVI loading, FastAPI backend |
| **Numerical Arrays** | `numpy`, `scipy` | `2.4.4`, `1.18.0` | `(H, W, B)` hypercubes, `np.memmap`, `scipy.ndimage`, Savitzky-Golay filter |
| **Geospatial / TIFF** | `rasterio`, `tifffile`, `Pillow` | `1.4.3`, `2026.9.20`, `12.2.0` | Multi-band/single-band GeoTIFF loading, PNG mask resizing (`NEAREST`), composite export |
| **Tabular & Plotting** | `pandas`, `matplotlib` | `3.0.5`, `3.10.9` | Feature matrices, CSV manifests, index heatmaps, annotation panels, Fold 4 box plots |
| **Image Morphology & ML** | `scikit-image`, `scikit-learn`, `joblib` | `0.26.0`, `1.9.0`, `1.5.3` | Morphological opening/closing, `StandardScaler`, `PCA`, `MLPClassifier`, `RandomForestClassifier`, model serialization |
| **Web Backend API** | `fastapi`, `uvicorn`, `pydantic`, `httpx` | `0.135.3`, `0.43.0`, `2.12.5`, `0.28.1` | Typed REST endpoints, CORS, Pydantic request validation, `TestClient` API testing |
| **Web Frontend** | `React`, `TypeScript`, `Vite`, `Tailwind CSS`, `lucide-react` | `19.0.0`, `5.7.3`, `6.2.0`, `4.0.9`, `0.475.0` | Interactive SPA, SVG spectral plotting, zoom modals, `Cmd+K` palette, CSS design system |
| **Legacy UI & Testing** | `streamlit`, `pytest` | `1.65.0`, `9.1.1` | Preserved 5-section research workbench (`app.py`), `208`-test regression suite |

---

## 11. Development History and Major Milestones

Verified from Git commit history (`git log`) and documented task reports (`docs/PROJECT_HISTORY.md`, `reports/`):

| Milestone / Task | Focus | Verified Outcome |
|---|---|---|
| **Tasks 1–2** (`16e7bf6` lineage) | Core cube abstraction & spectral ingestion | Built `HyperspectralCube`, GeoTIFF/TIFF-folder loaders, wavelength parser, RGB rejection, `sample_data/` (`64×64×7`) |
| **Task 3** | Inspection & non-destructive preprocessing | Multi-axis `inspect_cube()`, categorized quality audit, bad-band removal, `axis=2` SavGol, normalization |
| **Task 4** | Wavelength-aware indexing & masking | Nearest-band lookup, `NDVI`/`NDRE`/`GNDVI`/`SAVI`/`PRI`/`NDWI`, NDVI + `skimage` canopy masking (`89` historical tests) |
| **Tasks 5 & 5.1** | Feature engineering & alignment audit | Non-uniform derivatives, OLS red-edge slope & REIP, `FeatureMatrix`, `LeakageFreePCATransformer` (`fit_on_train_only`) |
| **Tasks 6 & 6.1–6.6B-R1** | Wheat Septoria dataset governance & audits | Built ENVI loader, `192`-group baseline audit, disjoint Otsu/gradient coordinate validation (`PARTIALLY_VERIFIED`), 4-date SWIR + 12 dpi VNIR streaming acquisition (`352` files), **`NO-GO` verdict** (`134→139` tests across macOS/Windows) |
| **Task 7A–7E-R2-R3** (`10fe479`..`1850e5f`) | Grapevine Leaf POC pivot & dual segmentation | MD5-verified 8-cube Specim IQ integration, Task 7D quality report, Task 7E 5-class conservative mask, Task 7E-R2 7-class inclusive mask, Task 7E-R2-R3 post-closing finite-pixel guard (`180` tests) |
| **Tasks 7F–7F-R4** | Manual polygon annotation protocol & rasterizer | Schema v1.0.0, 31 purposive templates + panels, concave hole validation, half-open pixel-center rasterizer (`194→197` tests) |
| **Tasks 8A & 9A** | Working Streamlit explorer & Final Report | Integrated Grapevine POC into `app.py`; generated 26-page `FINAL_MINOR_PROJECT_REPORT.pdf`/`.docx` |
| **Tasks 10A–10B** | React + FastAPI migration | Replaced Streamlit primary UX with FastAPI + React/Tailwind SPA, 1-cube cache, interactive pixel/ROI spectral chart (`204` tests) |
| **Task 10C** | UAVINE Aerial Field Monitoring | Integrated `korinthos_flight_2_line11_2023-rect` (`2594×2444×224`, UTM 34N), swath mask, canopy tiers, regional explorer (`uav_field.py`) |
| **Task 10D** | Guided 5-Step Analysis Workflow | Added `NewAnalysisWorkflowPage.tsx` orchestrating Step 1–5 real backend runs across UAVINE & Grapevine |
| **Tasks 10F–10H** | Experimental ML & Scientific Presentation | Audited Pearl Millet (TiHAN-gated), trained Wageningen Potato Deep MLP & Balanced RF (`src/models/potato_disease.py`), renamed section cleanly to **Machine Learning & Disease Detection** |
| **Tasks 10I–10J** (`1850e5f`) | Premium UI polish & GitHub handover | Upgraded typography (`36–40px` headings), collapsible sidebar, `Cmd+K` palette, zoom modals, toasts, skeletons, authored `docs/DEVELOPER_HANDOVER.md`, passed `208` pytest tests, pushed to `origin/main` |

---

## 12. Initial Hyperspectral Processing Foundation

Implemented under `src/data/`:

1. **Standardized Cube (`src/data/cube.py`):**
   - `HyperspectralCube` enforces strict 3D `(height, width, bands)` shape, validates 1D `float64` wavelength alignment (`len(wavelengths) == bands`), and tracks `wavelength_unit`, `metadata`, `source`, and `radiometric_status`.
   - Provides non-mutating `.clone()`, statistics (`min_val`, `max_val`, finite voxel checks), band slicing, and pixel spectrum lookup (`get_spectrum(row, col)`).
2. **TIFF / Spectral Folder Loader (`src/data/image_loader.py`):**
   - `load_multiband_tiff()` reads multi-band GeoTIFFs via `rasterio` (with `tifffile` fallback), transposing rasterio's `(bands, height, width)` to internal `(height, width, bands)` while preserving CRS and affine `transform`.
   - `load_uploaded_band_files()` sorts single-band spectral `.tif`/`.tiff` uploads by parsed numeric wavelengths, checks spatial dimension uniformity, and stacks them cleanly along `axis=2`.
3. **Wavelength Parser (`src/data/wavelength_parser.py`):**
   - Extracts numeric center wavelengths from filenames (e.g., `band_705nm.tif` -> `705.0 nm`) using unit-aware regex (`nm`, `um`/`µm` auto-converted `×1000` to `nm`) and flags missing/ambiguous tags.
4. **Input Validators (`src/data/validators.py`):**
   - `validate_cube()` validates spatial shape, band count, strictly monotonic ascending wavelengths, finiteness (`NaN`/`Inf`), and **explicitly rejects standard RGB previews** (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`) or 3-channel synthetic RGB inputs disguised as HSI cubes.
5. **ENVI / HySpex Binary Loader (`src/data/envi_loader.py`):**
   - `parse_envi_header()` & `parse_envi_header_text()` parse `samples`, `lines`, `bands`, `data type` (`1,2,3,4,5,12,13,14,15`), `interleave` (`bil`/`bip`/`bsq`), `header offset`, `byte order` (`0` little-endian / `1` big-endian), `wavelength`, `wavelength units`, `data ignore value`, and `acquisition date`.
   - `load_envi_cube()` & `load_envi_cube_from_handle()` verify exact file byte length (`header_offset + lines × samples × bands × itemsize`), support read-only `np.memmap` loading, transpose to `(lines, samples, bands)`, and refuse `.jpg`/`.png` previews.

---

## 13. Preprocessing Methodology

Implemented under `src/preprocessing/`, orchestrated sequentially by `PreprocessingPipeline` (`src/preprocessing/pipeline.py`):

```mermaid
flowchart LR
    InCube["Original Cube (Immutable Input)"] --> Insp1["Baseline Inspection (inspect_cube)"]
    Insp1 --> Invalid["Invalid-Value Handler (spectral_interpolate / spatial_median / raise / keep)"]
    Invalid --> BadBands["Bad-Band Detection & Exclusion (detect_bad_bands + user windows)"]
    BadBands --> Smooth["Spectral-Only Savitzky-Golay (scipy.signal.savgol_filter axis=2)"]
    Smooth --> Norm["Numerical Scaling (MinMax / Standardize / L2 / None)"]
    Norm --> Insp2["Post-Processing Inspection + Quality Report"]
    Insp2 --> OutCube["Processed Cube + Radiometric Provenance Log"]
```

**Pipeline Explanation:** The original `HyperspectralCube` is never modified in place; each stage clones/transforms into a new array and records exact parameters inside `PreprocessingResult`.

Module-by-module implementation:
1. **Inspection (`src/preprocessing/inspection.py`):** `inspect_cube()` profiles four axes: spatial shape/footprint, spectral continuity/gaps, global numerical min/max/mean/std/quantiles, and per-band finite ratios + signal noise estimation.
2. **Quality Diagnostics (`src/preprocessing/quality.py`):** `assess_cube_quality()` classifies findings into `QualitySeverity` (`VALID`, `WARNING`, `ERROR`) covering zero-variance dead bands, excessive non-finite percentages, constant tiles, negative reflectance anomalies, and low spectral dynamic range.
3. **Invalid-Value Handling (`pipeline.py`):** Replaces `Inf` with `NaN` and resolves holes using `'spectral_interpolate'` (1D linear interpolation across valid neighbor bands per pixel), `'spatial_median'`, `'raise'`, or `'keep'`.
4. **Bad-Band Removal (`src/preprocessing/bad_bands.py`):** `detect_bad_bands()` marks channels exceeding `nan_threshold_pct` (`default 20%`), zero-variance bands, or user-configured exclusion windows (`water-absorption windows`), removing them synchronously from both `cube` (`axis=2`) and `wavelengths`.
5. **Spectral Smoothing (`src/preprocessing/smoothing.py`):** `apply_savitzky_golay_smoothing()` wraps `scipy.signal.savgol_filter` strictly along `axis=2` (`window_length` odd `>=5`, `polyorder=2` default) so **zero spatial blurring** occurs across leaf boundaries or lesions.
6. **Normalization (`src/preprocessing/normalization.py`):** Supports `NONE`, `MIN_MAX` (`[0, 1]`), `STANDARDIZE` (zero-mean unit-variance per band or spectrum), and `L2_VECTOR` ($\mathbf{x}/\|\mathbf{x}\|_2$). Crucially, applying mathematical normalization sets `is_radiometric_reflectance = False` so mathematical scaling is never misreported as physical reflectance.

---

## 14. Vegetation Indices and Mathematical Formulations

Implemented in `src/vegetation/wavelength_selection.py` and `src/vegetation/indices.py`. Rather than assuming fixed band positions, every index queries `find_nearest_band()` / `extract_band_by_wavelength()` within a configurable nanometer tolerance (`±Δλ`, default `20.0 nm`, `PRI` `12.0 nm`, `NDWI` `30.0 nm`). All division operations compute in `float64` (`_safe_normalized_difference`), setting non-finite inputs or zero denominators explicitly to `np.nan` (`float32` output) and returning `IndexStatus.UNAVAILABLE` if any channel is missing or two channels resolve to the same physical band.

| Index | Mathematical Formula | Target Wavelengths | Agronomic / Biophysical Meaning | Grapevine Specim IQ Selected Bands | UAVINE Specim AFX-10 Selected Bands |
|---|---|---|---|---|---|
| **NDVI** | $\frac{R_{\text{NIR}} - R_{\text{RED}}}{R_{\text{NIR}} + R_{\text{RED}}}$ | NIR `800 nm`, Red `665 nm` | Chlorophyll absorption vs. spongy mesophyll cell scattering; primary canopy presence & greenness indicator | `798.77 nm` / `663.81 nm` | `800.34 nm` / `663.82 nm` |
| **NDRE** | $\frac{R_{\text{NIR}} - R_{\text{RE}}}{R_{\text{NIR}} + R_{\text{RE}}}$ | NIR `800 nm`, Red-Edge `705 nm` | Red-edge transition sensitivity; resists saturation in dense chlorophyll canopies | `798.77 nm` / `705.57 nm` | `800.34 nm` / `704.53 nm` |
| **GNDVI** | $\frac{R_{\text{NIR}} - R_{\text{GREEN}}}{R_{\text{NIR}} + R_{\text{GREEN}}}$ | NIR `800 nm`, Green `550 nm` | Green reflectance sensitivity linked to total chlorophyll & nitrogen content | `798.77 nm` / `548.55 nm` | `800.34 nm` / `550.90 nm` |
| **SAVI** | $\frac{R_{\text{NIR}} - R_{\text{RED}}}{R_{\text{NIR}} + R_{\text{RED}} + L}(1+L)$ | NIR `800 nm`, Red `665 nm`, `L=0.5` | Suppresses soil/tray background brightness bias in sparse canopies | `798.77 nm` / `663.81 nm` (`L=0.5`) | **`Unavailable`** *(Radiance scale invalidates additive `L=0.5`)* |
| **PRI** | $\frac{R_{531} - R_{570}}{R_{531} + R_{570}}$ | `531 nm` vs `570 nm` (`±12 nm`) | Xanthophyll pigment epoxidation & photosynthetic light-use efficiency | `530.96 nm` / `569.12 nm` | `532.24 nm` / `569.61 nm` |
| **NDWI** (Gao) | $\frac{R_{\text{NIR}} - R_{\text{SWIR}}}{R_{\text{NIR}} + R_{\text{SWIR}}}$ | NIR `800 nm`, SWIR `1240 nm` | Canopy liquid water absorption sensitivity in shortwave infrared | **`Unavailable`** *(Sensor max `1003.58 nm`)* | **`Unavailable`** *(Sensor max `1003.82 nm`)* |

*(Note: On the `sample_data/` 7-band cube `[450, 500, 550, 650, 705, 750, 800] nm`, `NDVI`, `NDRE`, `GNDVI`, and `SAVI` resolve cleanly, `PRI` marks `Unavailable` because `531 nm` and `570 nm` both map to band index `2` at `550.0 nm`, and `NDWI` marks `Unavailable`.)*

---

## 15. Vegetation Masking and Segmentation

HyperCrop implements both a **generic canopy masker** and **domain-specific multi-class Grapevine leaf segmenters**:

1. **Generic Canopy Mask (`src/vegetation/masking.py`):**
   - `create_vegetation_mask()` thresholds `NDVI >= threshold` (handling `NaN` pixels safely) to produce `raw_mask`.
   - `refine_mask_morphology()` runs 3 spatial operations strictly on the 2D binary layer (`skimage.morphology`, with `scipy.ndimage` fallback): (1) binary `opening(disk(opening_radius))` to remove isolated speckle/thin bridges, (2) binary `closing(disk(closing_radius))` to fill minor interior holes, and (3) `remove_small_objects(min_component_size)` to discard noise fragments.
   - Outputs `VegetationMaskResult` with `raw_mask`, `cleaned_mask`, pixel counts, percentages, and 1:1 `(N, 2)` `[row, col]` coordinate lists without mutating cube spectral values.

2. **Grapevine Conservative 5-Class Mask (`src/datasets/grapevine_leaf_analysis.py`, Task 7E + R3 Guard):**
   - Designed strictly from label-independent Task 7D scene physics (`512×512` tray geometry):
     - **Label `1` (`calibration_puck`):** `VIS_mean >= 0.50` & `NDVI < 0.20` (closing `disk(1)`), dilated `2 px` (`NDVI < 0.35`) plus dark holder ring dilated `4 px` (`VIS_mean < 0.08`, `NDVI < 0.45`).
     - **Label `3` & `4` (`candidate_leaf_total`):** Finite core `& ~calibration_puck & (NDVI >= 0.45) & (NIR >= 0.18)`, refined via `refine_mask_morphology(opening(1), closing(1), min_size=100)`.
     - **Task 7E-R2-R3 Finite-Pixel Integrity Fix (Line 218):** Post-morphology applies `candidate_leaf_total = candidate_leaf_total & finite_core & (~calibration_puck)` so `closing(disk(1))` can never reintroduce `1×1`, `2×2`, or corner `3×3` `NaN`/`±Inf` holes back into leaf classes; non-finite pixels remain trapped cleanly in `uncertain` (`label == 2`).
     - **Label `4` (`potential_specular_glare`):** Leaf pixels where `>= 3` interior bands (`[410, 985) nm`) exceed reflectance `1.0`, OR broadband `(VIS_mean >= 0.35 & NIR >= 0.90)`. Non-glare leaf pixels stay `label == 3`.
     - **Label `0` (`background`) vs `2` (`uncertain`):** Remaining pixels satisfying `finite_core & NDVI < 0.42 & NIR < 0.27 & VIS_mean < 0.35` become `background` (`0`); mixed edges, cast shadows, and non-finite pixels become `uncertain` (`2`).

3. **Grapevine Inclusive 7-Class Mask (`src/datasets/grapevine_inclusive_leaf_analysis.py`, Task 7E-R2):**
   - Preserves `conservative_candidate_leaf` (`3`) intact and resolves boundary loss on chlorotic/anthocyanin-reddened margins and self-shadowed folds across a mutually exclusive 7-class partition (`{0..6}`):
     - **Label `4` (`inclusive_leaf_extension`):** Pixels outside conservative leaf matching 7 multi-cue conditions (`NDVI >= 0.25`, `NIR >= 0.28`, `VIS_mean < 0.35`, `Blue < 0.22`, `RedEdge - Blue >= 0.08`, `NIR - Red >= 0.12`, `NIR - Green >= 0.15`) that are either enclosed interior holes OR 8-connected within `ext_max_distance_px = 24.0 px` to the conservative core (preventing tray halogen gradient leaks).
     - **Label `5` (`potential_specular_glare`):** Specular glare union across conservative + extension pixels.
     - **Label `6` (`internal_shadow_candidate`):** Dark self-shadowed creases strictly enclosed within `binary_fill_holes(cons | ext | glare)` matching `finite_core & NDVI >= 0.40 & 0.02 <= NIR < 0.28`—kept strictly separate from external tray shadows (`label 2`).

---

## 16. Pixel Extraction and ROI Analysis

Implemented across three modules:
1. **`extract_vegetation_pixels()` (`src/vegetation/masking.py`):** Uses `np.argwhere(active_mask)` to extract aligned `(N_veg, B)` spectral arrays and `(N_veg, 2)` `[row, col]` coordinate maps.
2. **Grapevine Pixel / Rectangular ROI Extraction (`src/datasets/grapevine_dashboard.py` & `backend/main.py`):**
   - `extract_grapevine_spectrum(cube, row_start, row_end, col_start, col_end)` slices `[r0:r1, c0:c1, :]`, filters per-pixel finiteness (`np.all(np.isfinite(sub), axis=2)`), and computes full `204`-band `mean`, `std`, `q25`, and `q75` curves plus `has_gt_one` unclipped glare indicators, detector edge flags (`<406 nm`, `>=985 nm`), and 7-class inclusive label counts inside the ROI.
3. **UAVINE Aerial ROI Extraction (`extract_uav_region_summary()` in `src/datasets/uav_field.py`):**
   - Uses `UavFieldCube.extract_patch(r0, r1, c0, c1)` directly via memory-mapped `BIL` slicing without loading the full `2.84 GB` cube, filters valid non-zero swath pixels, converts pixel bounds to exact UTM Zone 34N meter bounding boxes via `EnviMapInfo.pixel_bounds_to_utm()`, computes regional index summaries (`mean`, `median`, `std`, `q25`, `q75`), canopy-tier composition, and `224`-band radiance `mean`/`q25`/`q75` curves.

---

## 17. Feature Engineering

HyperCrop maintains **two purpose-built feature engineering implementations**:

### A. General Pixel-Level Framework (`src/features/`)
Orchestrated by `build_feature_matrix()` (`src/features/feature_matrix.py`) into `FeatureMatrix`:
- **Summary & Non-Uniform Derivatives (`src/features/spectral_features.py`):** Global pixel spectral mean, std, min, max, AUC (trapezoidal integration over actual $\lambda$); first derivative $dS/d\lambda_i = \frac{S(\lambda_{i+1}) - S(\lambda_i)}{\lambda_{i+1} - \lambda_i}$ and second derivative $d^2S/d\lambda^2$ **strictly dividing by actual non-uniform $\Delta\lambda_i$** (never assuming uniform band spacing). `resolve_radiometric_units()` enforces honest unit strings (`reflectance/nm` vs `radiance/nm` vs `normalized value/nm`).
- **Red-Edge Slope & REIP (`src/features/red_edge.py`):** Ordinary least-squares linear slope ($dS/d\lambda$) inside `[650, 765] nm` (requiring `>=25 nm` span and coverage on both `<=705 nm` and `>=730 nm`), plus 3-point parabolic Lagrange Red-Edge Inflection Position (`reip_nm`) computed *only* if `>=5` narrowband channels exist across `[665, 765] nm`. Automatically marks `reip_nm` `Unavailable` on coarse `7`-band cubes (`sample_data/` has only `[705.0, 750.0] nm`).
- **Index Features (`src/features/index_features.py`) & Validation (`src/features/validation.py`):** Appends available `VegetationIndexResult` maps into aligned `(N_veg, F)` matrices (`X`) while strictly keeping `[row, col]` out of predictive columns (`coordinates` preserved separately to prevent coordinate memorization), and `validate_feature_matrix()` flags `NaN`/`Inf`, zero-variance, duplicate, or collinear (`|r| > threshold`) features.

### B. Wageningen Potato Box Feature Vector (`src/models/potato_disease.py`, `126` features)
For every plant bounding box `[y1:y2, x1:x2]` inside masked `120×120×20` tiles (`marker_mask == 0`, `uncertain_mask == 0`, finite & non-zero, `>=9` valid pixels; scaled `/ 5000.0`):
- **5 × 20-Band Distribution Vectors (`100` features):** per-band `median` (`20`), `mean` (`20`), L2-normalized `spec_shape = median / ||median||_2` (`20`), interquartile range `q75 - q25` (`20`), and `std` (`20`).
- **8 Narrowband Spectral Indices × `{mean, std, q75}` (`24` features):**
  - `NDVI`: `(R800 - R670)/(R800 + R670)`
  - `NDRE`: `(R800 - R708)/(R800 + R708)`
  - `GNDVI`: `(R800 - R550)/(R800 + R550)`
  - `PRI`: `(R531 - R570)/(R531 + R570)`
  - `WBI` (Water Band Index proxy ratio): `clip(R900 / max(1e-4, R970), 0, 3)`
  - `CTR1` (Carter Stress Ratio): `clip(R695 / max(1e-4, R420), 0, 10)`
  - `CRI_RE` (Carotenoid Reflectance Index edge proxy): `clip(1/max(1e-3, R510) - 1/max(1e-3, R700), -50, 50)`
  - `red_edge_slope`: `(R710 - R680) / 30.0`
- **Spatial-Canopy Summary (`2` features):** `veg_fraction = mean(NDVI > 0.35)` and normalized YOLO bounding-box area `bw * bh`.
- Total feature dimension verified in code and metadata: **`100 + 24 + 2 = 126` float32 features**.

---

## 18. Dimensionality Reduction and PCA

Implemented in `src/features/dimensionality.py` via `LeakageFreePCATransformer`:
- **Problem Solved:** Compresses correlated high-dimensional hyperspectral feature matrices into orthogonal principal components while guaranteeing **zero train-test leakage**.
- **Modes (`PCAMode`):** `NONE`, `N_COMPONENTS` (fixed $k$), and `VARIANCE_TARGET` (default `0.95` cumulative variance).
- **Fit/Transform Isolation:**
  1. Drops all-missing columns observed strictly during `fit(X_train)` and records them in `excluded_all_missing_features`.
  2. Fits `SimpleImputer(strategy="median"|"mean")`, optional `StandardScaler`, and `sklearn.decomposition.PCA` **exclusively on `X_train`**.
  3. Calling `transform(X_val_or_test)` reuses those exact learned column masks, imputation medians, scaling means/variances, and eigenvectors unchanged.
- **Usage & Exploratory Safeguard:** Tested rigorously in `tests/test_pca_dimensionality.py` and integrated into Section 4 of `app.py` (with explicit UI labeling distinguishing `"Exploratory full-dataset preview"` from leakage-safe `"Fit on Train Only"`). *Note:* The Wageningen Potato pipeline uses all `126` domain-engineered features directly inside `StandardScaler + MLPClassifier/RandomForest` rather than PCA compression.

---

## 19. Complete Dataset Description

| Dataset | Official Source / DOI | Crop & Sensor | Dimensions & Bands | Wavelength Span | Dtype & Radiometry | Labels & Ground Truth | Used for Supervised ML? | Local Size / Status |
|---|---|---|---|---|---|---|---|---|
| **1. Initial Sample Cube (`sample_data/`)** | Synthetic repo fixture (`multiband_drone_cube.tif`, `drone_bands/`) | Generic synthetic canopy | `64 × 64 × 7` (`4,096` px) | `450–800 nm` (`[450, 500, 550, 650, 705, 750, 800]`) | `float32`, synthetic `[0.0700, 0.6000]` | None (synthetic test fixture) | **No** (software pipeline verification only) | `< 1 MB` committed in Git |
| **2. Wheat Septoria** | Recherche Data Gouv `doi:10.57745/WVP0FJ` (Paper: `10.1016/j.dib.2025.111404`) | Wheat leaves; HySpex `VNIR_1024_SN00601` & `SWIR_320me_SN3518` | VNIR `1370×1024×216`; SWIR `420×320×256` | VNIR `411.36–993.17 nm`; SWIR `964.18–2494.39 nm` | `uint16` BIL; **Raw DN** (`not reflectance`) | Pot/side/leaf treatment (`Infected`/`Non-infected`), static confidence; `_leaf*.csv` masks | **No — Marked `NO-GO`** | `6` documented acquisitions (`98 GiB` via `du -sh` in `minor project data/`, historical manifest `~111 GB` decimal, Git-ignored) |
| **3. Grapevine Leaf POC** | Recherche Data Gouv `doi:10.57745/WW7TY7` (Paper: `10.1038/s41597-023-02642-w`) | Grapevine (`Gamay`, `Fer`); Specim IQ | `512 × 512 × 204` (`8` cubes = `262,144` px/cube) | Non-uniform `397.32–1003.58 nm` | `float32` BIL; **Surface Reflectance** (`Spectralon SRS-40-010`) | Leaf-level tag (`Flavescence dorée`, `Healthy`, `Water stress`) + Dualex Chl/Flav/NBI (`0` pixel lesion masks) | **No — `NO-GO`** (descriptive POC + `31`-region annotation protocol only) | `~1.59 GiB` (`1.6G` local, Git-ignored) |
| **4. UAVINE Vineyard Field** | Zenodo `doi:10.5281/zenodo.24440224` & `github.com/aelsaer/uavine` | Korinthos Vineyard (`Day 2`, 2023-07-11); Specim AFX-10 | `2594 × 2444 × 224` (`1,553,277` valid swath px = `24.50%`) | `397.67–1003.82 nm` | `uint16` BIL; **Calibrated At-Sensor Radiance** (`(mW/cm^2*str*um)*1000`) | None (UTM Zone 34N WGS84 `0.03 m` GSD + GNSS + AISA nav track) | **No** (exploratory aerial screening only) | `~2.6 GiB` (`2.84 GB` `.dat` local, Git-ignored) |
| **5. Wageningen UAV Potato** | 4TU.ResearchData `doi:10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3` | Potato (*Solanum tuberosum*); UAV 20-band subset (`CC BY-NC 4.0`) | `1,100` tiles × `120 × 120 × 20` | `20` bands `[420–970] nm` | Tile ratios normalized `/5000.0` | `9,631` unmasked YOLO plant bounding boxes (`HLT`, `BLD`, `PVY`) + `marker_mask` + `uncertain_mask` + Folds `0–4` | **Yes** (`Deep MLP` & `Balanced RF` evaluated on Fold 4) | `551.13 MB` (`566 MiB` local incl. zips, Git-ignored) |
| **6. Pearl Millet Water-Stress** | `github.com/sankaraug/HSI-PearlMillet-WaterStress` | Pearl Millet; Resonon Pika-L UAV HSI | `282` spectral bands (spatial varies; raw cubes gated) | `400–1000 nm` | Gated externally on IIT-H TiHAN | `WW`, `WS1 (Day 12)`, `WS2 (Day 18)` (raw files inaccessible without approval) | **No** (gated access; zero ML model trained) | `0 B` local (`BLOCKED` metadata only) |

---

## 20. Wheat Septoria Dataset Analysis

Integrated and audited across **Tasks 6.1 through 6.6B-R1** (`src/datasets/wheat_septoria.py`, `wheat_septoria_integrity.py`, `wheat_septoria_coordinates.py`, `wheat_septoria_multidate.py`, `wheat_septoria_reconstruct.py`, `data/dataset_manifest.json`, and `diagnostics/`).

1. **Six Documented Acquisitions & Upstream Archive Defects:**
   - `20210311VNIR` (`-1 dpi` baseline, `55.58 GB` extracted, MD5 `376e6a...`): `96` scheduled (`Pot 01–48`, `G`/`D` sides), `92` on disk (`4` missing: `18_G, 21_G, 22_G, 23_G`), `82` clean after rejecting `6` all-zero binaries, `5` partial-zero binaries, `13` null-byte CSVs, and `32_G` misplaced inside `31_G/`.
   - `20210311SWIR` (`-1 dpi` baseline, `6.81 GB` extracted, MD5 `7ad4e3...`): `96` on disk, `93` clean (`18_D` files misplaced inside `18_G/`, `SWIR_data.csv` swapped `G/D` counts on `Pot 13` & `Pot 25`).
   - `20210320SWIR` (`8 dpi`, `5.11 GB`, `72/72` clean), `20210324SWIR` (`12 dpi`, `4.26 GB`, `60/60` clean), `20210330SWIR` (`18 dpi`, `2.55 GB`, `36/36` clean) — progressive pot shrinkage driven by destructive reference sampling at `4, 7, 10, 14, 17 dpi`.
   - `20210324VNIR` (`12 dpi`, `25,825,260,883 B` zip streamed via single-pass ZIP64 to `36,660,556,309 B` extracted, MD5 `095c20cd484ba6c4e6c27276944219f7`, `60/60` clean).

2. **Five Scientific Reasons Supervised Disease ML Remains `NO-GO`:**
   - **Raw Digital Numbers & Unexplained Drift (`CalibrationStatus: Partially available`):** Cubes store dark-subtracted `uint16` Raw DN (`header_offset` `3,547,136 B` VNIR / `1,974,272 B` SWIR; `data_ignore_value` `4095.0` VNIR / `16383.0` SWIR). Although an in-scene white `Spectralon SRS99` strip lies along top rows `~0..61`, the dataset lacks $R_{\text{panel}}(\lambda)$ certificates, exact strip ROI bounds, and MATLAB calibration scripts. Stationary bright-strip Raw DN drifts `~2.3–2.5%` across dates (`11,042 -> 11,301.5 -> 11,320.0 DN` at `1650 nm`), confounding disease progression with illumination variance.
   - **Unresolved Annotation Crop Registration (`PARTIALLY_VERIFIED`):** Leaf outline CSVs (`_leaf*.csv`) were produced from MATLAB R2021a reframed images (`781` cols VNIR; `307` cols SWIR, horizontally flipped `cube_col = 320 - col1 + dc` proved via `.jpg = rot90(994 nm, k=1)`, `r = 0.99934`), but per-image crop start offsets (`dc ~ 95..120` VNIR, `dc ∈ [-13, 0]` SWIR) were omitted. Disjoint landmark QC (`Otsu` centerlines on `L0/L2` vs. held-out gradient edges on `L1`) yielded only `22/96` VNIR (`-1 dpi`) and `4/96` SWIR (`-1 dpi`) / `12/264` across 4 SWIR dates at `PARTIALLY_VERIFIED` (`67.4%` `AMBIGUOUS`, `25.0%` `QC_FAILED`), keeping `allow_labelled_pixel_export = False`.
   - **Unverified Cross-Date Physical Leaf Identity (`0 / 276`):** Leaves are re-mounted manually on imaging days (`35.3 px` median vertical shift, up to `100.9 px`), with `17` SWIR scans exhibiting non-monotonic `(L1, L2, L3)` order or rank swaps (`POT21_G`).
   - **No Pixel-Level or Dated Symptom Truth:** `Data_description.csv` carries only static inoculation status (`Infected`/`Non-infected`) and a single static `Confidence level` (`1` or `2`, triggered by senescence even on `19` `Non-infected` leaves), with zero symptom onset dates or lesion masks.
   - **No Model Training Executed:** Zero HybridSN or pixel disease classifiers were trained; `wheat_septoria*.py` preserves audit gates strictly.

---

## 21. Grapevine Hyperspectral Analysis

Integrated in `src/datasets/grapevine.py`, `grapevine_quality.py`, `grapevine_leaf_analysis.py`, `grapevine_inclusive_leaf_analysis.py`, `grapevine_dashboard.py`, and `grapevine_annotation.py`.

1. **Authenticated 8-Sample Inventory (`doi:10.57745/WW7TY7`, Acquired `2020-09-10`, Specim IQ `512×512×204` `float32` `BIL` Reflectance across non-uniform `397.32–1003.58 nm`):**
   Every `.dat` (`213,909,504 B`) and `.hdr` (`2,007 B`, MD5 `7e9fe596a897d9986c435046cbb214a1`) is verified incrementally against `GRAPEVINE_POC_SAMPLE_MANIFEST` into a read-only private snapshot before constructing `HyperspectralCube`.

   | Sample ID | Variety | Vineyard Plot | Whole-Leaf Tag | Dualex Chl / NBI | Cons. Leaf Total (`px`) | Inc. Leaf Total (`px`) | Recovered (`px`) | Internal Shadow (`px`) | Glare (`px`) |
   |---|---|---|---|---:|---:|---:|---:|---:|---:|
   | `Fdga1` | Gamay | Couffouleux | Flavescence dorée | `13.1 / 3.50` | `69,052` | `69,318` | `+266` | `0` | `2,657` |
   | `Okga1` | Gamay | Couffouleux | Healthy | `32.5 / 10.55` | `59,948` | `59,972` | `+24` | `591` | `612` |
   | `Noga1` | Gamay | Couffouleux | Water stress | `18.6 / 5.27` | `66,966` | `69,972` | `+3,006` | `710` | `124` |
   | `Fdfe1` | Fer | Couffouleux | Flavescence dorée | `19.3 / 5.11` | `31,482` | `31,511` | `+29` | `1` | `4` |
   | `Okfe1` | Fer | Couffouleux | Healthy | `34.3 / 10.23` | `33,593` | `33,595` | `+2` | `7` | `54` |
   | `Nofe1` | Fer | Couffouleux | Water stress | `15.8 / 4.06` | `30,374` | `31,463` | `+1,089` | `0` | `0` |
   | `Fdga11` | Gamay | Rabastens | Flavescence dorée | `14.1 / 3.83` | `32,296` | `32,599` | `+303` | `20` | `4,870` |
   | `Okga6` | Gamay | Rabastens | Healthy | `32.4 / 8.90` | `35,203` | `35,440` | `+237` | `5` | `827` |

   *(Counts verified directly from `reports/grapevine_task_7e_r2_r3/valid_pixel_parity_8cubes.csv` confirming `8/8` exact `np.array_equal` parity after the Task `7E-R2-R3` post-closing finite-pixel integrity fix across `262,144` px/cube.)*

2. **Grapevine Processing & Visualization Flow:**

```mermaid
flowchart TD
    AuthLoad["MD5-Verified Snapshot Loader (grapevine.py)"] --> RGBCIR["Calibrated RGB (663.8/548.5/449.4 nm) & CIR (798.8/663.8/548.5 nm)"]
    AuthLoad --> ConsMask["Task 7E+R3 Conservative Mask (0..4) with Post-Closing finite_core Guard"]
    ConsMask --> IncMask["Task 7E-R2 Multi-Cue Inclusive Mask (0..6): +Margins (4), Glare (5), Fold Shadows (6)"]
    IncMask --> Indices["5 Reflectance Indices: NDVI, NDRE, GNDVI, SAVI, PRI (NDWI Omitted >1003.58 nm)"]
    IncMask --> Spectra["204-Band Pixel / Rectangular ROI Reflectance Curves (Edge Bands Flagged, Unclipped >1.0)"]
```

   **Workflow Explanation:** One cube (`~204 MiB`) is loaded on demand. Conservative masking isolates confident green interiors, Task `7E-R2` recovers attached chlorotic/anthocyanin tissue (e.g., `+3,006 px` on reddened `Noga1`) and separates internal folds, vegetation indices run over the selected scope (`inclusive_leaf`, `conservative_leaf`, or `full_scene`), and spectral plots retain non-uniform wavelengths while flagging detector noise regions (`<406 nm`, `>=985 nm`).

3. **31-Region Manual Polygon Annotation Preparation (`Tasks 7F–7F-R4`, `grapevine_annotation.py`):**
   - `annotation_region_plan.csv` defines **`31` purposively selected rectangular regions** (`4` each on `7` cubes + `3` on `Okfe1`; `~14.2%` of 8-cube surface area: **`22` windows of `110×110` px, `7` of `100×110` px, and `2` of `105×110` px [`Fdfe1_R04`, `Fdga11_R02`]**, historical Task 7F plan) targeting serrated red edges, heavy glare ridges, Spectralon pucks, internal folds, and tray cast shadows.
   - `grapevine_annotation.py` validates strict `(column, row)` pixel-center coordinates, rejects self-intersections, degenerate/collinear vertices, concave hole escapes, nested/overlapping holes, and cross-category interior overlaps (`leaf`, `non_leaf`, `ambiguous`), and rasterizes half-open `[c - 0.5, c + 0.5) × [r - 0.5, r + 0.5)` grids cleanly without altering input JSON templates.
   - **31 Blank Templates & Blinded Protocol Boundary:** All **`31` JSON templates** under `reports/grapevine_task_7f_annotation_protocol/templates/*.json` (`schema_version: "1.0.0"`, `protocol_version: "7F-1.0"`) remain intentionally **blank** (`"polygons": []`, `"annotator_id": ""`, `"annotation_date": ""`, `"notes": ""`); per Task `7F-R4`, all `31/31` validate under `allow_empty_template=True` (enforcing `str` metadata types and key parity) and reject `EMPTY_POLYGONS` under strict mode (`allow_empty_template=False`). Paired blinded assets total **`80` files** (`annotation_region_plan.csv`, `annotation_schema.json`, `31` blank templates, `31` mask-free RGB/CIR panels in `visualizations/panels/`, `8` contact sheets in `visualizations/contact_sheets/`, and `8` context sheets in `visualizations/region_selection_context_separate/`). No human-labelled ground truth exists yet, whole-leaf conditions (`Flavescence dorée` vs `Water stress`) are **not** pixel masks, and zero Grapevine disease classifiers were trained (`n=8` cubes).

---

## 22. UAVINE Field-Monitoring Analysis

Integrated in `src/datasets/uav_field.py` (`Task 10C`) from Zenodo `doi:10.5281/zenodo.24440224` (`https://github.com/aelsaer/uavine`, `CC-BY-4.0` / `BSD-3-Clause`):

1. **Selected Flight Strip Verified Specifications (`datasets/uav_field_poc/HS_images-Day2/`):**
   - **File:** `korinthos_flight_2_line11_2023-rect.{dat,hdr,txt}` (Day 2, acquired `11 July 2023`).
   - **Binary Size & Format:** `.dat` = **`2,840,201,728` bytes** (`2.84 GB` decimal / `2.65 GiB`); `.hdr` = `6,936` bytes; `.txt` = `135,730` bytes (`1,221` AISA WGS-84 navigation records, alt `49.97–50.41 m`, mean heading `43.05°`); plus `GNSS.zip` (`165,795` bytes). *(Note: compressed `.zip` download size `~659.05 MB` recalled from archive metadata is unverified locally because the flight `.zip` is absent from disk.)*
   - **Dimensions & Radiometry:** `2,594 rows × 2,444 cols × 224 bands`, little-endian `uint16` `BIL`, wavelengths `397.67–1003.82 nm`, radiometric quantity parsed directly from `.hdr`: **`Radiance (mW/cm^2*str*um)*1000.00`** (`is_radiometric_reflectance = False`).
   - **Geospatial Bounds (`map info`):** Projected **UTM Zone 34N (`WGS 84`)**, `0.03 m × 0.03 m` (`3 cm`) GSD, full raster extent Easting `655,633.844–655,707.164 m` (`73.32 m`), Northing `4,202,282.711–4,202,360.531 m` (`77.82 m`).

2. **UAVINE Processing Pipeline:**

```mermaid
flowchart LR
    Memmap["Memory-Mapped BIL Cube (UavFieldCube 2594x2444x224)"] --> Footprint["Valid Swath Masking (1,553,277 px / 24.50%)"]
    Footprint --> Composites["Robust Percentile Stretch RGB (650.3/550.9/466.0 nm) & CIR (800.3/650.3/550.9 nm)"]
    Footprint --> RadianceIdx["Supported Radiance Ratios: NDVI (0.2939), NDRE (0.2330), GNDVI (0.2286), PRI (-0.0351)"]
    RadianceIdx --> Tiers["Optical NDVI Tiers: Outside Swath, Bare Soil (<0.20), Sparse (0.20-0.45), Moderate (0.45-0.65), Dense (>=0.65)"]
    Footprint --> ROI["Interactive UTM Patch Extractor (Pixel Bounds -> UTM Meters + 224-Band IQR Spectrum)"]
```

   **Workflow Explanation:** Because `uint16` `BIL` flight lines are `2.84 GB`, `UavFieldCube` never loads the full array into RAM at once—instead probing 5 signature bands (`460, 550, 665, 705, 800 nm`) to separate `1,553,277` valid swath pixels (`24.50%`) from zero-padded georectified borders (`6,339,736` total raster cells). Verified full-swath index means (`compute_uav_vegetation_indices`) are: `NDVI = 0.2939`, `NDRE = 0.2330`, `GNDVI = 0.2286`, `PRI = -0.0351`.
   - **Why `SAVI` and `NDWI` Are Omitted:** `SAVI` adds `L=0.5` calibrated for `[0, 1]` surface reflectance (`Radiance` scale `~0–10,000+` renders `L=0.5` meaningless); `NDWI` requires `~1240 nm` SWIR outside `397.67–1003.82 nm`.
   - **Scientific Guardrails:** At-sensor radiance is **never** relabeled as surface reflectance; this single georectified strip is **not** a stitched `7 km²` field orthomosaic; and NDVI canopy greenness tiers reflect foliage vigor contrast only, **not** disease diagnosis or water-stress classification.

---

## 23. Potato Hyperspectral Dataset

Verified directly from `src/models/potato_disease.py`, `models/potato_disease_metadata.json`, and `datasets/potato_disease_poc/`:
- **Source & License:** 4TU.ResearchData — `doi:10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3` (*"Data underlying the publication: Deep Spatial-Spectral Fusion of UAV RGB and Hyperspectral Imagery for Potato Plant Disease Detection"*), License **`CC BY-NC 4.0`**.
- **Downloaded Modality & Size:** `band_subset_20b_tiles` + `labels` + `marker_mask` + `uncertain_mask` across all 5 official spatial folds (`0–4`): **`1,100` tiles** (`220` per fold), spatial shape `120 × 120 × 20` per tile at `20` calibrated wavelengths (`420, 440, 500, 510, 531, 550, 570, 670, 672, 680, 690, 695, 700, 708, 710, 770, 800, 850, 900, 970 nm`). Total extracted + zip directory size on disk is **`551.13 MB`** (`~532.8 MB` unpacked excluding the three metadata zip archives `labels.zip`, `marker_mask.zip`, `uncertain_mask.zip`; prompt historically cited `~503.33 MB` / `~566 MiB du`).
- **Pixel Filtering & Plant Boxes:** Both `marker_mask` and `uncertain_mask` PNGs are resized with `PIL.Image.Resampling.NEAREST`; pixels where masks equal `0`, values are finite, and spectral max `> 0` form the valid pixel mask. Across all `1,100` tiles, **`9,631`** valid YOLO bounding boxes (`>=9` valid pixels inside box) were extracted across 3 classes:
  - `0: HLT` — Healthy potato plant canopy
  - `1: BLD` — Bacterial blackleg (*Erwinia* / `BLD`)
  - `2: PVY` — Potato Virus Y (`PVY`)
- **Official Zero-Overlap Spatial Cross-Validation Folds:**

| Split | Official Folds | Tiles | `HLT` Boxes | `BLD` Boxes | `PVY` Boxes | Total Boxes |
|---|---|---:|---:|---:|---:|---:|
| **Training** | Folds `0, 1, 2` | `660` | `5,034` | `368` | `394` | **`5,796`** |
| **Validation** | Fold `3` | `220` | `1,658` | `125` | `136` | **`1,919`** |
| **Held-Out Test** | Fold `4` | `220` | `1,643` | `133` | `140` | **`1,916`** |
| **Total** | `0–4` | **`1,100`** | `8,335` | `626` | `670` | **`9,631`** |

Partitioning strictly by field cross-validation fold prevents neighboring plant pixels or overlapping tiles from appearing in both training and evaluation splits.

---

## 24. Pearl Millet Water-Stress Dataset Investigation

Verified directly from `PEARL_MILLET_BLOCKER_INFO` (`src/models/potato_disease.py` lines `69–84`) and `backend/main.py`:
- **Official Repository:** `https://github.com/sankaraug/HSI-PearlMillet-WaterStress`
- **Documented Acquisition Specs:** Resonon Pika-L UAV hyperspectral camera, `282` spectral bands (`400–1000 nm`), 3 documented classes: `Well-Watered (WW)`, `Water-Stressed Day 12 (WS1)`, and `Water-Stressed Day 18 (WS2)`.
- **Access & Implementation Audit:** Inspection confirmed that the public GitHub repository hosts only benchmark code stubs and summary tables—**actual labelled hyperspectral cubes are gated behind an institutional request/approval form on IIT Hyderabad's TiHAN portal (`https://tihan.iith.ac.in/TiAND.html`)**.
- **Scientific Safeguard (`Task 10F` & `10H`):** No supervised Pearl Millet water-stress model was trained, and no synthetic or substitute data was introduced. Instead, the UI presents **Crop Water-Stress Assessment** explaining clearly that water-stress screening is currently supported via exploratory hyperspectral indices (`NDVI`, `PRI`, etc.) and spectral curves while supervised water-stress modeling remains pending institutional dataset access.

---

## 25. Machine-Learning Methodology

Supervised crop-disease ML is implemented exclusively for the **Wageningen UAV Potato** dataset (`src/models/potato_disease.py`, invoked via `scripts/train_potato_disease_model.py`). Because PyTorch and `ultralytics` are absent from the verified runtime environment, the system implements a PyTorch-free **scikit-learn neural & tree classification pipeline** over official YOLO plant bounding boxes (`HLT`, `BLD`, `PVY`).

```mermaid
flowchart LR
    Tiles["1,100 Tiles 120x120x20 (Folds 0..4)"] --> Masking["Apply NEAREST marker_mask & uncertain_mask + Finite Check"]
    Masking --> CropBoxes["Extract Annotated YOLO Boxes (9,631 boxes, >=9 valid px)"]
    CropBoxes --> Feat["126-D Feature Extractor (Stats/Shape + 8 Indices + VegFraction/Area)"]
    Feat --> Split["Official Zero-Overlap Spatial Split: Train (0..2), Val (3), Test (4)"]
    Split -->|"Train Only Seed 42 Rebalancing"| MLP["StandardScaler + Deep MLP (126->256->128->64->3)"]
    Split -->|"Full Unresampled Train"| RF["StandardScaler + Balanced Random Forest (200 trees, depth 18)"]
    MLP --> Eval["Evaluate Unresampled Val (Fold 3) & Held-Out Test (Fold 4)"]
    RF --> Eval
    Eval --> Save["Serialize to models/potato_disease_dl_artifact.joblib & .json"]
```

**Training Pipeline Explanation:** All spatial preprocessing, feature extraction, and fold partitioning keep training (`660` tiles, `5,796` boxes), validation (`220` tiles, `1,919` boxes), and held-out test (`220` tiles, `1,916` boxes) isolated across field plots. Class rebalancing applies **strictly to the training split (`Folds 0–2`)** so Validation (`Fold 3`) and Test (`Fold 4`) preserve natural field prevalence (`~85.8%` HLT, `~6.9%` BLD, `~7.3%` PVY). Both `StandardScaler` transformers fit exclusively on their respective training split.

---

## 26. MLP Architecture and Training

- **Implementation:** `sklearn.pipeline.Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(...))])` in `src/models/potato_disease.py` (Note: NOT a PyTorch `torch.nn.Module`; uses `scikit-learn` `MLPClassifier`).
- **Network Topology:** `126 (Input Features) → 256 (ReLU) → 128 (ReLU) → 64 (ReLU) → 3 (Softmax Classes: HLT, BLD, PVY)`.
- **Optimizer & Hyperparameters:**
  - `activation="relu"`, `solver="adam"`, `alpha=1e-2` (L2 regularization), `learning_rate_init=1e-3`
  - `batch_size=min(64, max(8, len(X_train_bal) // 4))` (`64`), `max_iter=120`, `early_stopping=True`, `n_iter_no_change=12`, `random_state=42`.
- **Training-Split Rebalancing (Folds `0–2` Only):** Because healthy boxes (`5,034`) outnumber `BLD` (`368`) and `PVY` (`394`) by `>12:1`, training indices are deterministically resampled (`rng = np.random.default_rng(42)`): majority `HLT` is capped at `target_hlt = min(len(hlt_idx), max(len(bld_idx), len(pvy_idx)) * 4)` (`1,576`), while `BLD` and `PVY` are upsampled with replacement to `target_hlt // 2` (`788` each), then shuffled prior to `mlp_pipe.fit()`.

---

## 27. Balanced Random Forest

- **Role:** Interpretable classical ensemble baseline evaluated under identical features and Fold `0–2 / 3 / 4` boundaries.
- **Implementation:** `Pipeline([("scaler", StandardScaler()), ("rf", RandomForestClassifier(...))])`.
- **Hyperparameters (`src/models/potato_disease.py` lines `374–389`):**
  - `n_estimators=200`, `max_depth=18`, `class_weight="balanced"`, `n_jobs=-1`, `random_state=42`.
  - Fit directly on the **unresampled** training folds (`X_train`, `5,796` boxes) using inverse class-frequency sample weighting inside scikit-learn.

---

## 28. Evaluation Metrics

Computed on unresampled Validation (`Fold 3`, `1,919` boxes) and Held-Out Test (`Fold 4`, `1,916` boxes) via `_evaluate_predictions()`:
1. **Overall Accuracy:** $\frac{\text{Correct Predictions}}{N}$ — sensitive to dominant `HLT` class prevalence (`85.75%` of Fold 4).
2. **Balanced Accuracy:** $\frac{1}{K}\sum_{c=1}^{K} \text{Recall}_c$ — treats `HLT`, `BLD`, and `PVY` equally regardless of sample count.
3. **Macro F1-Score:** Unweighted arithmetic mean of per-class $F_1 = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$ across `{HLT, BLD, PVY}`.
4. **Weighted F1-Score:** Support-weighted per-class $F_1$.
5. **Per-Class Precision, Recall, F1, Support & 3×3 Confusion Matrix:** Computed strictly over labels `[0, 1, 2]` with zero-division protection.

---

## 29. Experimental Results

All values below are verified directly against `models/potato_disease_metadata.json` (generated by `scripts/train_potato_disease_model.py` and packaged in Git commit `1850e5f`):

### Held-Out Test Set (`Fold 4` — `1,916` Pre-Localized Plant Boxes across `220` Unseen Tiles)

| Model | Overall Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| **Primary Deep MLP (`126→256→128→64→3`)** | **89.87%** | **79.84%** | **0.7500** | **0.9040** |
| **Balanced Random Forest (`200` trees, depth `18`)** | **91.44%** | **72.88%** | **0.7543** | **0.9117** |

### Validation Set (`Fold 3` — `1,919` Plant Boxes across `220` Tiles)

| Model | Overall Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| **Primary Deep MLP** | `88.28%` | `77.74%` | `0.7155` | `0.8905` |
| **Balanced Random Forest** | `90.93%` | `68.95%` | `0.7255` | `0.9050` |

---

## 30. Confusion Matrix and Class-Wise Analysis

Verified directly from `models/potato_disease_metadata.json` (`Fold 4`, rows = Actual, columns = Predicted):

### Primary Deep MLP — Held-Out Fold 4 Confusion Matrix & Class-Wise Table

```text
              Predicted
              HLT   BLD   PVY
Actual HLT   1521    71    51     (Support: 1,643)
Actual BLD     29    90    14     (Support:   133)
Actual PVY     24     5   111     (Support:   140)
```

| Class | Description | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| `HLT` | Healthy potato canopy | `0.9663` | `0.9257` | `0.9456` | `1,643` |
| `BLD` | Bacterial blackleg | `0.5422` | `0.6767` | `0.6020` | `133` |
| `PVY` | Potato Virus Y | `0.6307` | `0.7929` | `0.7025` | `140` |

### Balanced Random Forest — Held-Out Fold 4 Confusion Matrix & Class-Wise Table

```text
              Predicted
              HLT   BLD   PVY
Actual HLT   1585    39    19     (Support: 1,643)
Actual BLD     47    77     9     (Support:   133)
Actual PVY     47     3    90     (Support:   140)
```

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `HLT` | `0.9440` | `0.9647` | `0.9542` | `1,643` |
| `BLD` | `0.6471` | `0.5789` | `0.6111` | `133` |
| `PVY` | `0.7627` | `0.6429` | `0.6977` | `140` |

---

## 31. Model Comparison

- **Why Random Forest Achieves Higher Overall Accuracy (`91.44%` vs `89.87%`):** Under `~85.8%` healthy (`HLT`) natural prevalence in Fold 4, Random Forest predicts `HLT` conservatively (`96.47%` HLT recall, `58` false positives vs. `122` false positives on MLP), maximizing overall accuracy and majority-class precision (`BLD` precision `0.6471`, `PVY` precision `0.7627`). However, RF misses nearly `42.1%` of `BLD` (`77/133` recalled) and `35.7%` of `PVY` (`90/140` recalled).
- **Why Deep MLP Achieves Substantially Higher Balanced Accuracy (`79.84%` vs `72.88%`, `+6.96 pts`):** Training-split class rebalancing shifts the Deep MLP decision boundary toward diseased sensitivity, recovering **`67.67%` of `BLD` (`90/133`)** and **`79.29%` of `PVY` (`111/140`)** at the tradeoff of lower healthy specificity (`71` + `51` `HLT` boxes flagged as false alarms).
- **Scientific Takeaway:** Neither model is universally superior—deployment choice depends on whether a screening application prioritizes **disease recall** (`Deep MLP`) to catch early infection or **false-alarm precision** (`Balanced Random Forest`). Neither model operates as an end-to-end YOLO box detector, nor do these potato parameters transfer to Grapevine, UAVINE, Wheat, or Pearl Millet.

---

## 32. FastAPI Backend Architecture

Implemented in `backend/main.py` (`1,053` lines) exposing `app = FastAPI(title="HyperCrop Health Intelligence API", version="10A-1.0.0")`:
- **CORS:** Configured for `http://localhost:5173`, `http://127.0.0.1:5173`, `4173`, and local regex origins.
- **Environment-Configurable Roots:** Resolves `HYPERCROP_GRAPEVINE_DIR`, `HYPERCROP_UAV_DIR`, `HYPERCROP_POTATO_DIR`, `HYPERCROP_POTATO_MODEL_PATH`, and `HYPERCROP_POTATO_META_PATH` cleanly with safe repository defaults (`datasets/*`, `models/*`).
- **Thread-Safe Bounded Caching:** Uses `threading.Lock()` around `OrderedDict` LRU caches: `_CUBE_CACHE` (max `1` Grapevine cube in memory), `_ANALYSIS_CACHE` (max `2` Grapevine analysis bundles), `_INDEX_MAP_PNG_CACHE` (max `2` heatmap PNG sets), `_UAV_CUBE_CACHE` (max `1` UAV flight wrapper), and `_UAV_ANALYSIS_CACHE` (max `1` UAV analysis bundle), calling `gc.collect()` upon eviction.
- **Error Handling:** Validates coordinates and numeric bounds using Pydantic (`422`), maps missing IDs/datasets to `HTTP 404`, invalid regions to `HTTP 400`, and cube MD5/HDR mismatches to `HTTP 422`.

```mermaid
flowchart LR
    APIReq["POST /api/experimental/potato/predict (tile_id, fold, model_choice)"] --> LoadPaths["Resolve Artifact & Dataset Paths"]
    LoadPaths --> PredictFn["predict_potato_tile_boxes() (src/models/potato_disease.py)"]
    PredictFn --> LoadTile["Load 120x120x20 NPZ + NEAREST Marker/Uncertain Masks"]
    LoadTile --> ExtractFeat["Extract 126-D Features for Valid YOLO Boxes"]
    ExtractFeat --> JoblibLoad["Load primary_pipeline or baseline_pipeline (.joblib)"]
    JoblibLoad --> PredictProba["Run predict() & predict_proba() (HLT, BLD, PVY)"]
    PredictProba --> RenderPNG["_draw_potato_tile_png() (Matplotlib Bounding Boxes -> Base64 PNG)"]
    RenderPNG --> APIResp["Return JSON: tile_image, tile_accuracy, per-box probabilities, 20-band spectra"]
```

**Potato Inference Pipeline Explanation:** Unlike training, inference reads only the requested Fold 4 `.npz` tile, applies `marker_mask` and `uncertain_mask`, extracts `126`-dimensional features for each annotated box, scores them through the serialized `StandardScaler + MLP/RF` pipeline in `potato_disease_dl_artifact.joblib`, overlays color-coded prediction boxes (`green=HLT`, `amber=BLD`, `red=PVY`), and returns per-box probabilities and `median_20b_spectrum` for interactive frontend inspection.

---

## 33. API Reference

Complete verified inventory of all **12 endpoints** defined in `backend/main.py` lines `295–1053`:

| Method | Endpoint | Purpose | Input | Output |
|---|---|---|---|---|
| `GET` | `/api/health` | Service status, Grapevine POC availability, active cached sample | None | JSON (`status`, `dataset_doi`, `dataset_availability`, `supported_indices`, `scientific_policy`) |
| `GET` | `/api/samples` | Lists all 8 manifest Grapevine samples, readiness, and Dualex metadata | None | JSON (`samples[]`, `cube_dimensions`, `wavelength_range_nm`, `dataset_availability`) |
| `GET` | `/api/samples/{sample_id}/metadata` | Sample MD5 verification hashes, dimensions, calibration formula, Dualex readings | Path: `sample_id` | JSON (`sample_id`, `dimensions`, `md5_verified`, `calibration`, `dualex_leaf_level`) |
| `GET` | `/api/samples/{sample_id}/visualizations` | Base64 PNGs for RGB, CIR, conservative mask, inclusive mask, overlay & legend | Path: `sample_id`; Query: `tolerance_nm` (`5.0–30.0`, default `20.0`) | JSON (`bands_nm`, `images{rgb,cir,conservative_mask,inclusive_mask,comparison_overlay}`, `legend[]`) |
| `GET` | `/api/samples/{sample_id}/indices` | Maps & statistics for `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI` (`NDWI` omitted) | Path: `sample_id`; Query: `tolerance_nm` (`20.0`), `savi_l` (`0.1–1.0`, `0.5`), `scope` (`inclusive_leaf` \| `conservative_leaf` \| `full_scene`) | JSON (`indices[]`, `unavailable_indices[]`, `disclaimer`) |
| `GET` | `/api/samples/{sample_id}/segmentation` | 5-class conservative vs. 7-class inclusive pixel counts, deltas & explanations | Path: `sample_id`; Query: `tolerance_nm` (`20.0`) | JSON (`summary`, `comparison_rows[]`, `explanations`) |
| `POST` | `/api/samples/{sample_id}/spectrum` | 204-band unclipped reflectance stats & inclusive class breakdown | Path: `sample_id`; JSON `SpectrumRequest` (`mode`, `col`/`row` or box bounds) | JSON (`wavelengths`, `mean_spectrum`, `q25_spectrum`, `q75_spectrum`, `has_gt_one`, `class_breakdown`) |
| `GET` | `/api/uav/flights` | Discovers local UAVINE flight lines and GNSS reference coordinates | None | JSON (`available`, `flights[]`, `gnss_ground_points[]`, `dataset_doi`, `license`) |
| `GET` | `/api/uav/flights/{flight_id}/analysis` | Aerial RGB/CIR composites, canopy tiers, 4 ratio heatmaps, UTM extent & nav log | Path: `flight_id`; Query: `tolerance_nm` (`5.0–30.0`, default `20.0`) | JSON (`metadata`, `geospatial`, `images`, `indices[]`, `unavailable_indices[]`, `disclaimer`) |
| `POST` | `/api/uav/flights/{flight_id}/region` | Regional UTM bounds, canopy breakdown, index means & 224-band radiance curve | Path: `flight_id`; JSON `UavRegionRequest` (`mode`, coordinates) | JSON (`utm_bounds`, `regional_indices`, `condition_breakdown`, `mean/q25/q75_spectrum`) |
| `GET` | `/api/experimental/status` | Pearl Millet TiHAN blocker status + Potato metadata & up to 50 Fold 4 test tiles | None | JSON (`pearl_millet_water_stress`, `potato_disease_dl{available, metadata, heldout_test_tiles}`) |
| `POST` | `/api/experimental/potato/predict` | Runs live `primary_mlp` or `baseline_rf` inference on a Fold 4 tile | JSON `PotatoPredictRequest` (`tile_id`, `fold="4"`, `model_choice`) | JSON (`tile_image`, `tile_accuracy`, `total_evaluated_boxes`, `boxes[]`, `wavelengths_nm`, `disclaimer`) |

---

## 34. React Frontend Architecture

Built in `frontend/src/` using React `19`, TypeScript `5.7`, Vite `6.2`, Tailwind CSS `v4`, and `lucide-react`:
- **Root State & Orchestration (`App.tsx`):** `WorkspaceShell` wrapped in `ToastProvider` manages `activePage` (`NavPageId`, defaulting to `"new_analysis"`), `selectedSampleId`, `selectedFlightId`, `toleranceNm` (`20.0`), `saviL` (`0.5`), `indexScope` (`"inclusive_leaf"`), and global keyboard listeners (`Cmd+K` / `Ctrl+K` toggling `CommandPalette`). Ref-guarded `useEffect` hooks avoid redundant reloads when toggling views on cached samples/flights.
- **API Client & Types (`src/api/client.ts`, `src/types/api.ts`):** Typed wrapper around `fetch` parsing FastAPI `detail` error responses cleanly and matching every backend JSON schema interface-for-interface.
- **Persistent Shell (`src/components/Layout.tsx`):** Deep forest-green (`#10281e`) left navigation rail organizing **Primary Workspaces** (`New Analysis`, `Machine Learning & Disease Detection`) and **Research Explorer** (`Overview`, `Sample Analysis`, `Vegetation Health`, `Spectral Explorer`, `Segmentation Comparison`, `Field Monitoring`), collapsible desktop sidebar (`336px` ↔ `92px`, stored in `localStorage`), Advanced Parameters sliders (`Band tolerance`, `SAVI L`), dataset readiness badges, responsive mobile drawer, and sticky top context bar with sample/flight dropdowns and `Quick Jump` (`⌘K` / `Ctrl+K`) trigger.

---

## 35. Guided Analysis Workflow

Implemented in `frontend/src/pages/NewAnalysisWorkflowPage.tsx` (`1,729` lines) providing a connected 5-step execution pipeline across UAVINE and Grapevine datasets:

```mermaid
stateDiagram-v2
    [*] --> Step1_SelectDataset
    Step1_SelectDataset --> Step2_Configure: Select UAVINE Flight Line 11 or Grapevine Sample (1 of 8)
    Step2_Configure --> Step3_RunAnalysis: Toggle supported composites, masks, indices & ROI
    Step3_RunAnalysis --> Step4_ExploreResults: Run live FastAPI calls (or load session cache)
    Step4_ExploreResults --> Step5_Summary: Inspect interactive outputs, ROI curves & heatmaps
    Step5_Summary --> Step1_SelectDataset: Start Another Analysis
```

**Step-by-Step Comparison Between Tracks:**
1. **Step 1 (Select Dataset):** User picks **UAVINE Flight Line 11** (`2594×2444×224`, calibrated radiance, UTM 34N) or **Grapevine Leaf POC** (choose 1 of `8` cubes), verifying local readiness badges.
2. **Step 2 (Configure Analysis):** Tracks filter available controls strictly by sensor science:
   - *UAVINE path:* RGB, CIR, Valid Swath Mask & Canopy Tiers, optional Rectangular ROI bounds, and `NDVI`/`NDRE`/`GNDVI`/`PRI` (`SAVI` and `NDWI` explicitly explained as excluded).
   - *Grapevine path:* RGB & CIR, Conservative & Inclusive Segmentation, `NDVI`/`NDRE`/`GNDVI`/`SAVI`/`PRI` (`NDWI` excluded) with scope selector & `SAVI L` slider, and `204`-band ROI/single-pixel spectral extraction.
3. **Step 3 (Run Analysis):** Displays queued operations, checks `fullRunCacheRef` signature cache (`Force Re-run` button if cached), dispatches real parallel/sequential API requests (`/api/uav/*` or `/api/samples/*`), and emits real completion/cache/error toasts.
4. **Step 4 (Explore Results):** Renders strictly the products selected in Step 2 using `ZoomableImage` and `SpectralChart`, allowing live ROI dragging (`handleUpdateUavRegionInResults` / `handleUpdateGrapeSpectrumInResults`) directly on the results screen.
5. **Step 5 (Assessment Summary):** Summarizes exact dataset metadata, operations performed, observed numerical metrics, and dataset-specific scientific limitations.

---

## 36. Research Explorer

Six dedicated exploratory pages under `frontend/src/pages/`:
1. **Overview (`OverviewPage.tsx`):** Platform scope, animated KPI cards (`8/8` cubes, `512×512`, `Reflectance`, `5 Indices`), explorer navigation cards, "Can / Cannot Determine" scientific guardrails, and sortable/clickable 8-sample inventory table with whole-leaf Dualex Chlorophyll & NBI columns.
2. **Sample Analysis (`SampleAnalysisPage.tsx`):** Displays sample metadata + Dualex cards alongside zoomable RGB, CIR, Conservative Mask, Inclusive Mask, Blended RGB Overlay, and the 7-class color legend.
3. **Vegetation Health (`VegetationHealthPage.tsx`):** Toggles evaluation region scope (`Inclusive Leaf`, `Conservative Leaf`, `Full 512×512 Scene`), renders spatial heatmaps with colorbars + descriptive tables (`Mean`, `Median`, `Std Dev`, `Valid px`) for `NDVI`, `NDRE`, `GNDVI`, `SAVI`, and `PRI`, and documents excluded `NDWI (1240 nm)`.
4. **Spectral Explorer (`SpectralExplorerPage.tsx`):** Combines `InteractiveImageSelector` (Single Pixel click or Rectangular ROI box drag + numeric coordinate inputs) with `SpectralChart` (`204`-band curve, IQR band, low-SNR edges, `>1.0` glare threshold) and selection finite-pixel / inclusive class breakdown pills.
5. **Segmentation Comparison (`SegmentationComparisonPage.tsx`):** Contrasts 5-class conservative vs. 7-class inclusive counts with animated KPI cards (`Recovered Leaf Extension`, `Specular Glare`), dedicated `Uncertain` vs. `Internal-Shadow` cards, side-by-side zoomable masks, and a 7-metric class breakdown table.
6. **Field Monitoring (`FieldMonitoringPage.tsx`):** Visualizes UAVINE geospatial metadata (`GSD`, `Swath Footprint %`, `UTM Extent`, `Spectral Grid`), aerial RGB/CIR, NDVI Canopy Condition Tiers (`5` classes), 4 aerial index maps, and interactive UTM patch spectral/regional index extraction.

---

## 37. Machine Learning & Disease Detection Interface

Implemented in `frontend/src/pages/ExperimentalModelsPage.tsx` (named `"Machine Learning & Disease Detection"` across sidebar, header context bar, and page title per Task 10H):
- **Primary Section — Potato Disease Classification:** Showcases held-out Fold 4 results (`89.87%` Deep MLP accuracy, `79.84%` balanced accuracy, `0.7500` macro F1; `91.44%` Balanced Random Forest; `1,916` Fold 4 bounding boxes across `HLT`, `BLD`, `PVY`), explicitly notes pre-localized YOLO bounding-box formulation (not an end-to-end YOLO detector), renders side-by-side metric comparison bars, class-wise P/R/F1 table, color-coded `3×3` confusion matrix, and an **Interactive Held-Out Tile Inference** panel (`Tile ID` dropdown across Fold 4 tiles, `Primary Deep MLP` vs `Balanced Random Forest` selector, `ZoomableImage` detection overlay, clickable per-box probability table, and 20-band `SpectralChart`).
- **Compact Section — Crop Water-Stress Assessment:** Explains that water-stress assessment is supported through hyperspectral vegetation indices and spectral screening, while a separately trained supervised water-stress classifier is unavailable because institutional approval is required for the Pearl Millet reference dataset (`HSI-PearlMillet-WaterStress`).

---

## 38. UI/UX Features

All verified as actively mounted and wired in `App.tsx`, `Layout.tsx`, `index.css`, and pages:
- **Typography Scale & Warm Ivory / Forest-Green Identity (`index.css`):** Plus Jakarta Sans + Inter + JetBrains Mono (`index.html`); `34–38px` page titles, `26–28px` section headings, `20–22px` card headings, `16–17px` body copy (`1.62` line-height), `16–16.5px` sidebar links, and `15–15.5px` tables on `#f7f6f2` warm ivory canvas with `#10281e` / `#2d6a4f` forest-green accents.
- **Collapsible Sidebar (`Layout.tsx`):** `336px` expanded vs `92px` icon-only collapsed state persisted via `localStorage`, animated active left indicator bars, and responsive mobile header drawer.
- **Global Command Palette (`CommandPalette.tsx`):** Triggered via `Cmd+K` (macOS) / `Ctrl+K` (other OS) or the sticky header `Quick Jump` button; filters all `8` pages, `8` Grapevine samples, and UAV flight lines with `↑`/`↓`/`Enter`/`Esc` keyboard navigation.
- **Animated KPI Cards (`AnimatedMetricValue.tsx` & `.kpi-card`):** Smooth cubic-eased `520ms` initial mount count-up guarded by `hasAnimatedRef` so unrelated re-renders never re-trigger animation.
- **Fullscreen Zoomable Images & Charts (`FullscreenModal.tsx`, `ZoomableImage.tsx`, `SpectralChart.tsx`):** Every scientific composite/heatmap/mask/tile overlay offers an `Expand` button opening a `50%–350%` interactive zoom modal; `SpectralChart` provides an enlarged `900×460` SVG canvas with live dark-green cursor tooltip (flipping edges cleanly) and an `Expand Chart` fullscreen mode.
- **Interactive Image Selector (`InteractiveImageSelector.tsx`):** `540px` square canvas with crisp live `(x, y)` / `ROI [c0..c1, r0..r1]` badge, crosshair / cyan drag box, and `onMouseDown` `stopPropagation` isolating the corner `Expand` trigger from ROI dragging.
- **Toast Notifications & Loading Skeletons (`ToastProvider.tsx`, `SkeletonLoaders.tsx`):** Real event/error toasts at bottom-right; shimmer skeletons (`SamplePageSkeleton`, `IndicesPageSkeleton`, `MLPageSkeleton`); and lightweight `220ms` `.animate-page-enter` page transitions keyed on `activePage`.

---

## 39. Data Flow and End-to-End Processing

```mermaid
sequenceDiagram
    participant User
    participant React as React Frontend (App & Pages)
    participant Vite as Vite Proxy (/api/*)
    participant API as FastAPI (backend/main.py)
    participant Core as src/ Core & ML Modules

    User->>React: Selects Dataset / Configures Step 2 / Clicks Run Analysis
    React->>Vite: GET or POST /api/... (typed client.ts)
    Vite->>API: Proxy request to 127.0.0.1:8000
    API->>API: Check Bounded LRU Cache (_CUBE_CACHE / _UAV_ANALYSIS_CACHE)
    alt Cache Miss
        API->>Core: Authenticate MD5 / Open np.memmap / Compute Masks, Indices, or MLP Inference
        Core-->>API: Scientific arrays, stats DataFrames, predictions
        API->>API: Encode Base64 PNG visuals + Cache entry (gc.collect older)
    end
    API-->>Vite: Typed JSON + Base64 PNG Data URLs
    Vite-->>React: Parsed Response
    React-->>User: Render Animated KPIs, ZoomableImages, SpectralChart, & Real Toast
```

**Data Flow Explanation:** Every interactive request follows a strict unidirectional API contract with bounded backend RAM retention (`<=1` `204 MiB` Grapevine cube cached, UAV strip sliced via `np.memmap`) and responsive frontend rendering without duplicating scientific math in TypeScript.

---

## 40. Testing and Verification

### Automated Verification Executed During Final Documentation Audit (No Application Code Modified)

| Check | Command Run | Verified Result | Notes |
|---|---|---|---|
| **Full Python Regression Suite** | `MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra` | **`208 passed, 0 failed, 0 skipped, 10 warnings`** (`105.77s`) | Executed directly during this documentation review across all `32` `test_*.py` modules using self-contained synthetic & `tmp_path` fixtures (does not require raw datasets on disk). Warnings are `10` pre-existing advisory `rasterio.NotGeoreferencedWarning` and `tifffile` warnings. |
| **Targeted Web/ML/UAV Suite** | `MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra tests/test_potato_disease_model.py tests/test_web_backend.py tests/test_uav_field.py tests/test_grapevine_dashboard.py` | **`11 passed in 13.92s`** (`0` failed) | Pre-summary subset run (also included in the full `208`-test pass above); verifies FastAPI routes (`TestClient`), single-cube cache policy, Potato feature/split/metric contracts, UAVINE discovery/composites/UTM bounds, and Grapevine dashboard helpers. |
| **Frontend Type-Check & Build** | `cd frontend && npm run build` (`tsc -b && vite build`) | **Passed** (`exit 0`, `1,608` modules, `2.55s`) | Verified on unmodified `frontend/`; emits `dist/assets/index-CA2yrCg-.css` (`47.14 kB`) and `dist/assets/index-CO-PbxVc.js` (`420.76 kB`). |
| **Live Browser Verification** | Chrome DevTools MCP (`http://127.0.0.1:5173/`) | **Unavailable / Not Verified Live in Chrome** | Local Chrome lacked active `DevToolsActivePort`; verified statically via `tsc -b` + Vite build and live via `FastAPI TestClient` across Grapevine, UAVINE, and Potato Fold 4 endpoints. |

### Historical Baseline Milestones (Documented for Provenance Only)
- Task 4: `89` passed; Task 6.3B: `126` passed; Task 6.4/6.5: `132` passed; Task 6.6B-R1: `134` passed; Task 6.8C (Windows): `139` passed; Task 7E-R2-R3: `180` passed; Task 7F-R4: `197` passed; Task 10A/B: `204` passed. Current verified suite stands at **`208 passed`**.

---

## 41. Installation and Setup

### Fresh-Machine Prerequisites
- **Python:** `>= 3.10` (`3.13.1` verified)
- **Node.js:** `>= 18` (`npm` required for `frontend/`)
- **Git** & `~5 GB` optional disk space if downloading local Grapevine (`1.6 GB`), UAVINE (`2.6 GB`), and Potato 20-band (`~551 MB`) datasets.

### Step-by-Step Setup
```bash
git clone https://github.com/manavd005/hyperspectral-imaging.git
cd hyperspectral-imaging

# Python Environment (includes scientific stack + FastAPI + joblib ML + pytest)
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# React Frontend Environment
cd frontend
npm install
cd ..

# Optional environment template (never commit .env)
cp .env.example .env
```

---

## 42. Running the Application

Run backend and frontend simultaneously from the project root:

```bash
# Terminal 1: FastAPI Backend (http://127.0.0.1:8000)
source .venv/bin/activate
MPLCONFIGDIR=/tmp/mpl_cache python3 -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: React + Vite Development Server (http://127.0.0.1:5173)
cd frontend
npm run dev
```

Open **`http://127.0.0.1:5173/`** in your browser. Press **`Cmd+K`** (macOS) or **`Ctrl+K`** (Windows/Linux) for Command Palette quick navigation.

- **Optional Legacy Streamlit Workbench:** `MPLCONFIGDIR=/tmp/mpl_cache streamlit run app.py`
- **Reproduce Potato Model Training (`datasets/potato_disease_poc/` required):** `python3 -m scripts.train_potato_disease_model`

---

## 43. Repository Structure

```text
Hyperspectral imaging/
├── .env.example                             # Template for dataset override environment variables
├── .gitignore                               # Strictly excludes datasets/, minor project data/, node_modules/, dist/, .env
├── AGENTS.md & .agents/rules/               # Persistent AI/developer workspace guardrails
├── README.md & WEB_APP_README.md            # Root project overview & local web quick-start
├── pyproject.toml & requirements*.txt       # Python dependency manifests & pytest settings
├── app.py                                   # Preserved 5-section Streamlit UI (2,556 lines)
├── backend/main.py                          # FastAPI backend server (12 routes, 1-cube cache guard)
├── frontend/src/                            # React 19 + TypeScript + Tailwind v4 SPA
│   ├── api/client.ts & types/api.ts
│   ├── components/                          # Layout, CommandPalette, SpectralChart, ZoomableImage, etc.
│   └── pages/                               # NewAnalysisWorkflow, ExperimentalModels, Overview, Sample, Veg, Spectral, Seg, Field
├── data/dataset_manifest.json               # Machine-readable Wheat Septoria 6-acquisition archive manifest
├── models/                                  # Committed Potato Deep MLP & Balanced RF artifacts + metadata JSON
├── sample_data/                             # 64x64x7 lightweight GeoTIFF fixtures
├── scripts/                                 # Grapevine, Potato training, & Wheat Septoria reconstruction CLIs
├── src/
│   ├── data/                                # HyperspectralCube, TIFF/ENVI loaders, validators, wavelength parser
│   ├── preprocessing/                       # Inspection, quality, bad bands, axis-2 SavGol, scaling, pipeline
│   ├── vegetation/                          # Dynamic band selection, 6 vegetation indices, morphology masking
│   ├── features/                            # Non-uniform derivatives, REIP, FeatureMatrix, validation, LeakageFreePCA
│   ├── datasets/                            # Grapevine POC/7E/7E-R2/7F, UAVINE uav_field.py, Wheat Septoria audits, splitting
│   └── models/potato_disease.py             # 126-D Potato box pipeline (Deep MLP + Balanced RF)
├── tests/                                   # 32 automated test_*.py modules + __init__.py (208 tests)
├── docs/                                    # Complete documentation suite including DEVELOPER_HANDOVER.md & this summary
├── reports/                                 # Task 7D–9A Grapevine audits, annotation protocol, & academic report PDF/DOCX
└── diagnostics/                             # Task 6.x Wheat Septoria historical audit outputs
```

---

## 44. GitHub Publication and Developer Handover

- **Published Remote:** `https://github.com/manavd005/hyperspectral-imaging` (`branch: main`)
- **Latest Verified Commit:** `1850e5f519abacacf13ae59027837df6c6566b2e` (`feat: publish complete HyperCrop Health Intelligence platform and developer handover`, `183` files changed, `168` added, `15` modified, `0` deleted)
- **Verification Snapshot:** `git ls-files datasets/` is empty; `git ls-files models/` confirms both `.joblib` (`4,008,640 B`) and `.json` (`5,980 B`) are committed; `git ls-remote origin refs/heads/main` matches local `HEAD`; `docs/DEVELOPER_HANDOVER.md` provides complete fresh-machine onboarding instructions.

---

## 45. Technical Achievements

1. Built a unified, unit-tested Python hyperspectral pipeline supporting GeoTIFF, TIFF-band folders, memory-mapped `uint16` ENVI `BIL`/`BIP`/`BSQ` cubes, and `float32` calibrated reflectance cubes without RGB preview leakage.
2. Enforced zero silent band-index assumptions and explicit radiometric provenance across all indices (`SAVI` blocked on radiance, `NDWI` blocked below `1240 nm`, `REIP` blocked on coarse 7-band cubes).
3. Resolved boundary loss on non-green leaf lobes cleanly with mutually exclusive 5-class conservative vs. 7-class inclusive Grapevine segmentation, fixed post-morphological `NaN`/`Inf` reintroduction (`Task 7E-R2-R3`), and built a mathematically verified half-open polygon rasterizer (`Tasks 7F–7F-R4`).
4. Delivered genuine aerial UAV vineyard monitoring (`2,594×2,444×224` UTM 34N strip) running interactively on standard laptop RAM via bounded `np.memmap` slicing.
5. Implemented a spatial-fold leakage-free Potato disease classifier (`89.87%` / `79.84%` balanced accuracy Deep MLP vs. `91.44%` / `72.88%` Balanced Random Forest on `1,916` Fold 4 boxes) alongside a polished full-stack React + FastAPI web application (`208/208` pytest pass).

---

## 46. Scientific Limitations

1. **No Universal Cross-Crop Classifier:** Models are dataset-bound; Potato ML weights (`20`-band Wageningen tiles) do not apply to Grapevine, UAVINE, Wheat, or Pearl Millet.
2. **Pre-Localized Plant Box Classification (Not YOLO Detection):** Potato classification relies on official bounding boxes rather than proposing bounding boxes autonomously from raw imagery.
3. **Wheat Septoria Remains `NO-GO`:** Raw DN drift (`~2.5%`), unverified crop offsets (`PARTIALLY_VERIFIED`), unverified leaf identity (`0/276`), and absent pixel/dated labels block disease classification.
4. **Grapevine POC Remains Exploratory (`n=8`):** Whole-leaf diagnostic tags and Dualex numbers are not pixel lesion ground truth; `31`-region human polygon templates remain unannotated.
5. **UAVINE Radiance & Single-Strip Constraint:** Flight Line 11 stores at-sensor radiance (preventing reflectance-scaled `SAVI`) and spans `73.32 × 77.82 m` rather than a full `7 km²` field mosaic.
6. **Pearl Millet Access Gated:** No water-stress supervised classifier exists pending IIT Hyderabad TiHAN approval.

---

## 47. Software Limitations

1. **No Live Chrome DevTools Execution in Environment:** Chrome DevTools `DevToolsActivePort` was unavailable during automated runs, leaving live browser visual screenshots of the Tasks `10G–10I` React redesign unverified interactively by tool telemetry (`tsc -b` + `vite build` + `TestClient` API checks all passed).
2. **Single-Process In-Memory Caches:** `backend/main.py` holds 1-cube / 1-flight LRU caches per Uvicorn worker; multi-worker deployment without shared disk cache would reload cubes per worker.
3. **PyTorch / Ultralytics Absent in Target Python Stack:** Deep spatial-spectral CNN (`2D/3D-CNN` or end-to-end YOLO) architectures were constrained to scikit-learn `MLPClassifier` and `RandomForestClassifier`.
4. **Documentation Lag in Older Markdown Files:** Historical status docs (`docs/PROJECT_STATUS.md`, `docs/PROJECT_HISTORY.md`, `docs/PROJECT_ARCHITECTURE.md`) stop at Tasks `6.6B-R1`/`6.8C`; `AGENTS.md` and `docs/ANTIGRAVITY_HANDOFF.md` predate Tasks `8A–10J`. Use `docs/DEVELOPER_HANDOVER.md`, `README.md`, and this technical summary as current truth.
5. **Manual Dataset Retrieval for Active Cubes:** Unlike `scripts/reconstruct_dataset.py` (which automates Wheat Septoria ZIP64 streaming), Grapevine (`datasets/grapevine_poc/`), UAVINE (`datasets/uav_field_poc/`), and Potato (`datasets/potato_disease_poc/`) require manual placement per `docs/DEVELOPER_HANDOVER.md`.

---

## 48. Future Scope

1. **Complete Grapevine Manual Polygon Annotation (`Task 7G`):** Have independent human annotators label the 31 prepared blank templates under `reports/grapevine_task_7f_annotation_protocol/` and compute IoU, Precision, Recall, F1, and Boundary F1 against conservative and inclusive masks.
2. **End-to-End Plant Detector + Spatial-Spectral Fusion (Potato):** Integrate PyTorch / YOLOv8/YOLOv11 + 3D spatial-spectral CNN (`HybridSN` or multimodal RGB + 20-band fusion) over the full `6,203`-tile Wageningen dataset when GPU compute and `torch` dependencies are introduced.
3. **Pearl Millet Water-Stress Modeling:** Obtain institutional approval through IIT Hyderabad TiHAN (`HSI-PearlMillet-WaterStress`), enforce plot/plant-grouped splits, and train a water-stress model.
4. **Automated Dataset Fetchers & Mosaic Stitching:** Add reproducible CLI fetchers with MD5/CRC32 verification for Grapevine, UAVINE, and Potato subsets, plus Empirical Line reflectance calibration and multi-line UAV orthomosaic support.

---

## 49. Conclusion

**HyperCrop Health Intelligence** demonstrates how agricultural hyperspectral imaging can combine accessible interactive software engineering with uncompromising scientific discipline. Across `208` verified automated tests, modular Python packages (`src/`), a memory-safe `FastAPI` + `React 19` web platform, a preserved `Streamlit` workbench, and reproducible ML artifacts, the platform handles everything from `64×64×7` synthetic fixtures and `2.84 GB` georectified UAV strips to MD5-authenticated Grapevine leaf segmentation and spatial-fold Potato disease classification (`89.87%` Deep MLP / `91.44%` Balanced RF)—while explicitly documenting every physical, geometric, calibration, and dataset boundary rather than masking them behind overstated metrics.

---

## 50. References and Dataset Sources

1. **Wheat Septoria Hyperspectral Dataset:** Recherche Data Gouv, DOI `10.57745/WVP0FJ` (`https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/WVP0FJ`); associated descriptor Latchoumane et al. (2025), *Data in Brief*, Vol. 59, Article 111404, DOI `10.1016/j.dib.2025.111404` (`PMC11919375`).
2. **Grapevine Leaf Hyperspectral Dataset:** Ryckewaert et al., Recherche Data Gouv, DOI `10.57745/WW7TY7` (`https://entrepot.recherche.data.gouv.fr/citation?persistentId=doi:10.57745/WW7TY7`); *Scientific Data*, DOI `10.1038/s41597-023-02642-w`.
3. **UAVINE Aerial Vineyard Dataset:** Zenodo `10.5281/zenodo.24440224` (`https://doi.org/10.5281/zenodo.24440224`) and GitHub `https://github.com/aelsaer/uavine`.
4. **Wageningen UAV Potato Plant Disease Dataset:** 4TU.ResearchData, DOI `10.4121/ff427e5c-d454-4d03-a090-d504329e3cb3` (*"Deep Spatial-Spectral Fusion of UAV RGB and Hyperspectral Imagery for Potato Plant Disease Detection"*, `CC BY-NC 4.0`).
5. **Pearl Millet Water-Stress Reference Repository:** `https://github.com/sankaraug/HSI-PearlMillet-WaterStress` (raw HSI cubes gated via IIT Hyderabad TiHAN: `https://tihan.iith.ac.in/TiAND.html`).
6. **Core Hyperspectral Index & Filtering Literature Referenced in Code/Method Docs:** Rouse et al. (1974, `NDVI`), Barnes et al. (2000, `NDRE`), Gitelson et al. (1996, `GNDVI`), Huete (1988, `SAVI`), Gamon et al. (1992, `PRI`), Gao (1996, `NDWI`), Savitzky & Golay (1964, spectral smoothing).

---

## 51. Important Notes for Academic Report Preparation

1. **Separate Sections Cleanly by Dataset:** Never present Wheat Septoria, Grapevine POC, UAVINE, and Wageningen Potato as a unified dataset or universal classifier. Emphasize that supervised disease classification metrics (`89.87%` Deep MLP / `91.44%` RF) apply **exclusively** to `Wageningen Potato` pre-localized YOLO bounding boxes on Fold 4.
2. **Quote Verified Implementation Details:** State clearly that the Potato Deep MLP uses `scikit-learn`'s `MLPClassifier` (`126→256→128→64→3`), not PyTorch, because `torch`/`ultralytics` are not used in this codebase.
3. **Highlight Scientific Rigor as a Core Project Strength:** Examiners value honest scientific governance—frame the Wheat Septoria `NO-GO` audit, the Grapevine Task `7E-R2-R3` finite-pixel guard, the UAVINE `SAVI`/`NDWI` exclusion on radiance, and the Pearl Millet TiHAN blocker disclosure as intentional engineering achievements preventing spurious ML claims.
4. **Reuse Verified Visual Figures:** Existing Streamlit figures (`reports/final_application/screenshots/`), architecture diagrams (`reports/final_project_report/diagrams/`), and the 8 Mermaid diagrams in this document provide ready technical visuals; capture fresh browser screenshots of the Tasks `10G–10I` React UI locally at `http://127.0.0.1:5173/` before final report binding since automated Chrome debugging was unavailable during this audit.
5. **Fill Placeholder Academic Metadata:** Populate `[Student Name, Roll No., Department, Institution, Supervisor]` in Chapter 1 before submission.
