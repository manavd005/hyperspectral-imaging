# Antigravity Technical Handover Reference (`HyperCrop Health Intelligence`)

This document is the primary engineering and scientific reference for **HyperCrop Health Intelligence** (*Hyperspectral Drone Image Analysis for Crop Health Assessment and Stress Mapping*), synchronized to GitHub commit `10fe479bee605206544a3e7a58132399d7c5ac0c` (`main`) and verified on macOS (`Python 3.13.1`).

> **Verification Legend Applied Throughout:**
> - **`[Implemented & Tested]`**: Implemented in `src/`/`scripts/` and verified by `pytest -ra` (`165/165` passing on macOS `Python 3.13.1`, `108.43s`) or executed CLI/audit scripts.
> - **`[Partially Verified]`**: Empirically supported across subsets with unresolved external ambiguity (e.g., Wheat Septoria leaf CSV ROI transforms without MATLAB source anchors; Grapevine mask boundaries without manual leaf polygon truth).
> - **`[Known Defect / Deferred Next Task]`**: Confirmed by Task `7E-R2-R2` (`morph_closing(disk(1))` reintroducing core `NaN`/`Inf` pixels before R2 masking -> **Task `7E-R2-R3`**).
> - **`[Not Implemented / Explicitly Blocked]`**: Intentionally blocked by scientific gates (supervised disease ML on either 8-cube Grapevine POC or Wheat Septoria; pixel-level lesion segmentation).

---

## 1. Project Purpose & Domain Transition

**HyperCrop Health Intelligence** is a scientifically guarded Python and Streamlit framework for hyperspectral cube ingestion (`(height, width, bands)`), quality diagnostics, non-destructive signal preprocessing, dynamic wavelength-aware vegetation indexing, leaf-level mask/spectral analysis, and strict dataset governance.

1. **Phase 1 — Infrastructure & Wheat Septoria Audit (Tasks `1`–`6.8C`):** Built core cube, preprocessing, vegetation, feature, split, and ZIP64 reconstruction pipelines; audited Wheat Septoria (`doi:10.57745/WVP0FJ`) and declared **`NO-GO`** for supervised disease ML due to unverified ROI crops (`PARTIALLY_VERIFIED`), unverified cross-date `L1/L2/L3` leaf identity (`0/276`), uncalibrated `Raw DN`, and absent dated lesion labels.
2. **Phase 2 — Dataset Selection & Grapevine POC (Tasks `7A`–`7E-R2-R2`):** Task `7A` ([TASK_7A_DATASET_RESEARCH.md](research/TASK_7A_DATASET_RESEARCH.md)) audited 9 agricultural hyperspectral candidates and selected the **Grapevine Hyperspectral Leaf Dataset (`doi:10.57745/WW7TY7`)** (`score: 83/100`) as an 8-cube calibrated `float32` Specim IQ technical/descriptive POC (explicitly **NOT** approved for supervised disease classification).
3. **Current Checkpoint:** **Task `7E-R2-R2`** (*Targeted Leakage, Connectivity, and Non-Finite Pixel Audit*, `CONDITIONAL ACCEPTANCE`). Next authorized task awaiting user prompt: **Task `7E-R2-R3`** (*Post-Morphological Finite-Pixel Integrity Fix*).

---

## 2. Existing Architecture

```mermaid
flowchart TD
    APP["app.py (5-Section Streamlit Workbench)"]
    DATA["src/data/ (HyperspectralCube, GeoTIFF, ENVI BIL/BIP/BSQ Memmap, Validators)"]
    PREP["src/preprocessing/ (Inspect, Quality, Bad Bands, Axis-2 SavGol, Scaling, Pipeline)"]
    VEG["src/vegetation/ (find_nearest_band, Indices Suite, refine_mask_morphology)"]
    FEAT["src/features/ (Stats/Derivatives, Red-Edge/REIP, FeatureMatrix, Validation, PCA)"]
    GV["src/datasets/grapevine*.py (MD5 Manifest, Quality, Conservative & Inclusive Leaf Masks)"]
    WS["src/datasets/wheat_septoria*.py + base/splitting/label_schema (Archived Audits & Split Guards)"]
    SCR["scripts/ (Grapevine Quality/Leaf CLI + Wheat Septoria Reconstruct CLI)"]
    REP["reports/grapevine_task_7* & diagnostics/ (Verified Evidence Artifacts)"]

    APP --> DATA & PREP & VEG & FEAT & WS
    PREP --> DATA
    VEG --> DATA
    FEAT --> VEG & PREP
    GV --> DATA & PREP & VEG
    SCR --> GV & WS
    REP -. "Generated Outputs & Audits" .-> GV & WS
```

---

## 3. Repository Directory Structure

```text
├── AGENTS.md                                      # Persistent Antigravity project context (loaded automatically)
├── .agents/rules/                                 # always_on workspace rules (science, workflow, data integrity)
├── app.py                                         # Streamlit interactive workbench (5 sections; Task 6.x UI baseline)
├── data/
│   └── dataset_manifest.json                      # Wheat Septoria manifest (6 acquisitions + 3 CSVs)
├── datasets/
│   └── grapevine_poc/                             # Local-only 8 Grapevine cubes (1.59 GiB; gitignored via /datasets/)
├── minor project data/                            # Local-only Wheat Septoria cubes (~111 GB; gitignored)
├── docs/
│   ├── ANTIGRAVITY_HANDOFF.md                     # This master technical handover (current through Task 7E-R2-R2)
│   ├── ANTIGRAVITY_FIRST_SESSION.md               # Ready-to-paste read-only onboarding audit prompt
│   ├── research/TASK_7A_DATASET_RESEARCH.md       # 9-dataset comparative audit selecting Grapevine (10.57745/WW7TY7)
│   └── ...                                        # SETUP, PROJECT_STATUS, KNOWN_LIMITATIONS, NEXT_STEPS, etc.
├── reports/
│   ├── grapevine_task_7d/                         # Task 7D whole-scene radiometric/spatial quality audit
│   ├── grapevine_task_7e/                         # Task 7E frozen 5-class conservative leaf mask + spectra/indices
│   ├── grapevine_task_7e_audit/                   # Task 7E-R1 mask bias & uncertain-pixel audit
│   ├── grapevine_task_7e_r2/                      # Task 7E-R2 7-class inclusive multi-cue leaf mask + spectra
│   ├── grapevine_task_7e_r2_audit/                # Task 7E-R2-R1 independent audit (CONDITIONAL ACCEPTANCE)
│   └── grapevine_task_7e_r2_r2_audit/             # Task 7E-R2-R2 connectivity/leakage/non-finite audit (latest)
├── diagnostics/                                   # Wheat Septoria Task 6.1–6.6B-R1 ROI, multidate & provenance audits
├── scripts/
│   ├── assess_grapevine_quality.py                # CLI runner for Task 7D quality assessment
│   ├── analyze_grapevine_leaf_spectra.py          # CLI runner for Task 7E conservative leaf masking
│   ├── analyze_grapevine_inclusive_leaf_spectra.py# CLI runner for Task 7E-R2 inclusive leaf masking
│   └── reconstruct_dataset.py                     # CLI for Wheat Septoria reconstruction & validation
├── src/                                           # data/, preprocessing/, vegetation/, features/, datasets/
└── tests/                                         # 27 test_*.py files (165 pytest items)
```

*(Note: Phase 4 checklist references `reports/grapevine_task_7e_r2_r2`, whereas the committed directory in `10fe479` is named `reports/grapevine_task_7e_r2_r2_audit/`.)*

---

## 4. Grapevine POC Modules, Scripts & Segmentation Architecture

### A. Manifest & Authenticated Reflectance Loader (`src/datasets/grapevine.py`) **`[Implemented & Tested]`**
- Defines **`GRAPEVINE_POC_SAMPLE_MANIFEST`** (8 `GrapevineAcquisitionSpec` records from `doi:10.57745/WW7TY7`, Dataverse file IDs, byte lengths `213,909,504 B` `.dat` + `2,007 B` `.hdr`, and exact official `MD5` digests), **`SPECIM_IQ_GRAPEVINE_WAVELENGTHS_NM`** (non-uniform `204` bands `397.32–1003.58 nm`), and **`GrapevineRadiometricConfig`** (`Labsphere Spectralon SRS-40-010`, halogen `±50°`, `(512, 512, 204)`, `float32`, `BIL`, `byte_order=0`).
- **`verify_and_load_grapevine_reflectance_cube()`** enforces fail-closed security/provenance: rejects path traversal/symlinks/outside-root paths, verifies exact byte sizes and official MD5 digests once against read-only snapshot copies, sets `radiometric_status = "Reflectance"`, and provides `close_grapevine_snapshot()`.
- **`load_grapevine_unverified_candidate_cube()`** ensures unauthenticated ENVI files never receive `"Reflectance"` status.
- **`build_grapevine_poc_preprocessing_config()`** configures non-destructive `PreprocessingConfig(NormalizationMethod.NONE, radiometric_status=RadiometricStatus.REFLECTANCE)`.

### B. Task 7D Quality Audit (`src/datasets/grapevine_quality.py`, `scripts/assess_grapevine_quality.py`) **`[Implemented & Tested]`**
- Inspects each cube sequentially (`use_memmap=False`) via `assess_cube_band_quality()`, `assess_cube_spatial_quality()`, `compute_cube_vegetation_index_table()`, and `run_grapevine_poc_quality_assessment()`.
- Key verified results (`reports/grapevine_task_7d/TASK_7D_QUALITY_REPORT.md`): `0` `NaN`/`Inf`/negative/zero values across all `8` cubes; `0.400%–0.662%` voxels `> 1.0` occur physically on the in-scene `SRS-40-010` white puck (`1.04–1.05`) and specular curled NIR leaf ridges (`max = 1.2069`), so values `> 1.0` are preserved unclipped; sensor edges (`< 406 nm`, `>= 985 nm`) carry elevated noise (`SUSPICIOUSLY_NOISY_BANDS` warning); `NDWI` (`1240 nm`) is properly `UNAVAILABLE`.

### C. Frozen Conservative Mask (`src/datasets/grapevine_leaf_analysis.py`, `scripts/analyze_grapevine_leaf_spectra.py`) **`[Implemented & Tested]`**
- Preserves the frozen 5-class Task 7E baseline **`build_grapevine_candidate_leaf_mask()`** (`GrapevineMaskConfig` v2 with `background_nir_max = 0.27` absorbing bottom-tray halogen gradient):
  - `0`: `background` (`NDVI < 0.42 & NIR < 0.27 & VIS_mean < 0.35`)
  - `1`: `calibration_puck` (`VIS_mean >= 0.50 & NDVI < 0.20`, dilated `2 px` + dark holder rim `4 px`)
  - `2`: `uncertain` (complement fallback: dark cast tray shadows, red discoloured leaf tissue with high NIR, transitional margins, specks `< 100 px`, non-finite pixels)
  - `3`: `candidate_leaf` (`NDVI >= 0.45 & NIR >= 0.18` refined with `refine_mask_morphology`: `opening(disk(1))`, `closing(disk(1))`, `min_size=100`, minus glare)
  - `4`: `potential_specular_glare` (`>= 3` interior `[410, 985) nm` bands `> 1.0` OR `VIS_mean >= 0.35 & NIR >= 0.90` inside `candidate_leaf_total`)

### D. Multi-Cue Inclusive Mask (`src/datasets/grapevine_inclusive_leaf_analysis.py`, `scripts/analyze_grapevine_inclusive_leaf_spectra.py`) **`[Implemented & Tested / Conditional Acceptance]`**
- Extends the frozen Task 7E conservative core (`build_grapevine_inclusive_candidate_leaf_mask()`, `GrapevineInclusiveMaskConfig`) into **7 mutually-exclusive classes (`{0..6}`)**:
  - `0`: `background`
  - `1`: `calibration_puck` (inherited & locked first from Task 7E)
  - `2`: `uncertain`
  - `3`: `conservative_candidate_leaf` (non-glare conservative core)
  - `4`: `inclusive_leaf_extension` (non-glare recovered pixels requiring **both** spectral inflection `NDVI >= 0.25`, `NIR >= 0.28`, `VIS_mean < 0.35`, `Blue < 0.22`, `RedEdge - Blue >= 0.08`, `NIR - Red >= 0.12`, `NIR - Green >= 0.15` **and** `8-connected` propagation/hole-enclosure from conservative core `<= 24 px`; recovers `+4,956` genuine red/chlorotic leaf pixels across 8 cubes, notably `Noga1 +3,006 px` & `Nofe1 +1,089 px`, with `0` lower-tray leak)
  - `5`: `potential_specular_glare` (re-evaluated across `inclusive_leaf_total`)
  - `6`: `internal_shadow_candidate` (`NDVI >= 0.40 & 0.02 <= NIR < 0.28` enclosed strictly inside `binary_fill_holes(inclusive_leaf_total)`, isolating `Okga1 591 px` and `Noga1 710 px` dark leaf-fold shadows separately from external cast shadows)

---

## 5. Confirmed Unresolved Defect (`Task 7E-R2-R2 -> Next Task 7E-R2-R3`)

**Task 7E-R2-R2 (`reports/grapevine_task_7e_r2_r2_audit/TASK_7E_R2_R2_TARGETED_AUDIT.md`) Verdict: `CONDITIONAL ACCEPTANCE`:**
- **Proven Strengths:** `100.0%` (`4,956/4,956`) `8-connectivity` directly to original conservative leaf (`0` hole-fill-only pixels), `0/8` outer-border/lower-tray leakage, and clear vegetative spectra on recovered `Noga1`/`Nofe1` holes & lobes (`NIR 0.547–0.642`).
- **Confirmed Non-Finite Defect (`Deferred to Task 7E-R2-R3`):** In `src/datasets/grapevine_leaf_analysis.py` -> `refine_mask_morphology(closing_radius=1)` in `src/vegetation/masking.py`, `morph_closing(cleaned, footprint=disk(1))` runs *after* `finite_core` filtering, reintroducing `1x1` (`100%`), `2x2` (`100%`), and `3x3` corner (`4/9`) interior `NaN`/`Inf` pixels into `conservative_leaf_total` (`label 3`) before R2 runs. Synthetic Scenario 10 in `tests/test_grapevine_inclusive_leaf_analysis.py` only tests boundary `NaN`s, missing interior core `NaN`/`Inf` coverage.
- **Required Next Fix (`Task 7E-R2-R3`, DO NOT start unprompted):** Apply post-closing finite-pixel gating (`& finite_core`, routing non-finite pixels strictly to `uncertain`) plus independent synthetic interior `NaN`/`Inf` regression tests.

---

## 6. Rest of Codebase (`src/`, `app.py`, Wheat Septoria)

- **Core Pipeline (`src/data/`, `src/preprocessing/`, `src/vegetation/`, `src/features/`):** Generic `(H, W, B)` `HyperspectralCube`, GeoTIFF/TIFF-folder loaders, ENVI `np.memmap` BIL/BIP/BSQ loader (`envi_loader.py` supporting `load_envi_cube_from_handle` + `parse_envi_header_text`), RGB rejection, quality checks, axis-2 SavGol smoothing, numerical scaling (`is_radiometric_reflectance=False`), dynamic `find_nearest_band()` / `extract_band_by_wavelength()` (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`), `FeatureMatrix` 1:1 parity, `LeakageFreePCATransformer`.
- **Archived Wheat Septoria (`src/datasets/wheat_septoria*.py`, `scripts/reconstruct_dataset.py`):** Full baseline/multidate audits & cross-platform `shutil.disk_usage()` ZIP64 reconstruction framework preserved intact (`NO-GO` for supervised ML).
- **Streamlit Workbench (`app.py`):** 5-section interactive UI for sample GeoTIFFs and Wheat Septoria audits; **not yet integrated with Grapevine POC panels** (deferred).

---

## 7. Restored Local Environment & Test Baseline (Verified on macOS)

- **Interpreter & Packages:** `/usr/local/bin/python3` (`Python 3.13.1`, macOS Darwin `x86_64`), exact `requirements-lock.txt` versions verified (`numpy 2.4.4`, `scipy 1.18.0`, `pandas 3.0.5`, `matplotlib 3.10.9`, `streamlit 1.65.0`, `scikit-learn 1.9.0`, `rasterio 1.4.3`, `tifffile 2026.9.20`, `scikit-image 0.26.0`, `pytest 9.1.1`, `PIL 12.2.0`; `pip check` clean).
- **Automated Test Suite (`pytest -ra`):** **`165 passed, 0 failed, 0 skipped` (`10` advisory `rasterio`/`tifffile` warnings on GeoTIFF fixtures) in `108.43s`** across `27` test files (`4` new Grapevine suites: `test_grapevine_poc_radiometric.py` `18`, `test_grapevine_quality.py` `3`, `test_grapevine_leaf_analysis.py` `3`, `test_grapevine_inclusive_leaf_analysis.py` `2`).
- **Grapevine POC Dataset (`datasets/grapevine_poc/`, `1.59 GiB`, excluded from Git):** Restored locally from `doi:10.57745/WW7TY7` (`8` `.dat` + `8` `.hdr` files, `2020-09-10`, Gamay/Fer, Couffouleux/Rabastens, `Fdga1`, `Okga1`, `Noga1`, `Fdfe1`, `Okfe1`, `Nofe1`, `Fdga11`, `Okga6`).
- **Wheat Septoria Dataset (`minor project data/`, `~110.97 GB`):** Intact and excluded from Git.

---

## 8. Scientific Guardrails & Collaboration Workflow

1. **Active Scientific Rules:** No supervised ML, no disease-detection claims, and no lesion masks on either `8`-cube Grapevine POC or Wheat Septoria; keep conservative and inclusive pipelines separate; keep `{0..6}` classes mutually exclusive (`glare` `5` and `internal_shadow_candidate` `6` never conflated with leaf or background); preserve `204`-band non-uniform wavelengths and reflectance `> 1.0`; keep Gao `NDWI` `UNAVAILABLE`.
2. **Task-Prompt Review Workflow:** Follow the developer's exact prompt-review cycle (`ACCEPT` / `CONDITIONAL ACCEPTANCE` / `REJECT` between tasks). Never implement unrequested fixes or commit/push without explicit approval.
3. **Outdated General Docs Remaining (Deferred Doc Cleanup):** [README.md](../README.md), [PROJECT_STATUS.md](PROJECT_STATUS.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md), [NEXT_STEPS.md](NEXT_STEPS.md), [PROJECT_HISTORY.md](PROJECT_HISTORY.md), [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md), [DATA_DICTIONARY.md](DATA_DICTIONARY.md), and [SETUP.md](SETUP.md) still contain Task 6.x / `139`-test / Wheat Septoria-centric descriptions and lack Task 7A–7E-R2-R2 summaries; do not batch-rewrite them unless explicitly authorized.
