# Antigravity Technical Handover Reference (`HyperCrop Health Intelligence`)

This document is the primary engineering and scientific reference for a new Antigravity agent or collaborating developer opening the cloned `manavd005/hyperspectral-imaging` (`main`) repository on a separate machine without access to the original conversation logs or local raw data.

> **Verification Legend Applied Throughout:**
> - **`[Implemented & Tested]`**: Implemented in `src/`/`scripts/` and verified by `pytest` (`137/137` passing) or direct verified script execution on the reference macOS (`Python 3.13.1`) environment.
> - **`[Partially Verified]`**: Empirically supported across subsets with unresolved external ambiguity (e.g., Wheat Septoria leaf CSV ROI transforms without MATLAB source anchors).
> - **`[Documented / Untested on Target OS]`**: Documented workflow not yet executed on a separate remote OS (e.g., fresh-laptop `pip install -r requirements-lock.txt` on Linux/Windows, or `AppTest` with full `111 GB` local data).
> - **`[Not Implemented / Explicitly Blocked]`**: Intentionally excluded or blocked by scientific gates (supervised disease ML / HybridSN training, radiometric Raw DN -> reflectance calibration, pixel lesion segmentation).

---

## 1. Project Purpose

**HyperCrop Health Intelligence** is a modular Python and Streamlit system for agricultural hyperspectral cube (`(height, width, bands)`) ingestion, spatial/spectral/numerical diagnostics, non-destructive signal preprocessing, dynamic wavelength-based vegetation indexing, leakage-resistant feature extraction, and rigorous dataset/coordinate governance.

Its primary target domain is early crop-stress and disease assessment—specifically evaluated against the **Wheat Septoria** benchmark dataset (*Early detection of septoria infection on wheat leaves using hyperspectral imaging data*, `doi:10.57745/WVP0FJ`; Latchoumane et al., *Data in Brief*, 2025, `10.1016/j.dib.2025.111404`). Across **Tasks 1 through 6.6B-R1**, the full preprocessing, feature, validation, acquisition, and UI framework was built and verified, while systematic audits enforced an explicit **`NO-GO`** block against premature supervised ML training on Wheat Septoria until geometric, leaf-tracking, calibration, and ground-truth gaps are closed.

---

## 2. Existing Architecture

```mermaid
flowchart TD
    APP["app.py (5-Section Streamlit Workbench)"]
    DATA["src/data/ (HyperspectralCube, GeoTIFF, ENVI BIL/BIP/BSQ Memmap, Validators)"]
    PREP["src/preprocessing/ (Inspect, Quality, Bad Bands, Axis-2 SavGol, Scaling, Pipeline)"]
    VEG["src/vegetation/ (find_nearest_band, Indices Suite, NDVI Canopy Masking)"]
    FEAT["src/features/ (Stats/Derivatives, Red-Edge/REIP, FeatureMatrix, Validation, PCA)"]
    DS["src/datasets/ (Schemas, Splitting, Integrity, Coordinates, Multidate, Reconstruct)"]
    CLI["scripts/reconstruct_dataset.py + data/dataset_manifest.json"]
    DIAG["diagnostics/ (ROI Mapping, Acquisition, Multidate & Provenance Audits)"]

    APP --> DATA & PREP & VEG & FEAT & DS
    PREP --> DATA
    VEG --> DATA
    FEAT --> VEG & PREP
    DS --> DATA
    CLI --> DS
    DIAG -. "Audit Evidence & Scripts" .-> DS
```

- **Environment Portability:** [src/datasets/wheat_septoria.py](../src/datasets/wheat_septoria.py) reads `REAL_WHEAT_SEPTORIA_DIR = os.environ.get("WHEAT_SEPTORIA_DATA_DIR", "minor project data")` (see [.env.example](../.env.example)), keeping all code free of machine-specific home paths.
- **Persistent Agent Governance:** [.agents/rules/](../.agents/rules/) (`hyperspectral-science.md`, `development-workflow.md`, `data-integrity.md`) plus root [AGENTS.md](../AGENTS.md) enforce scientific rigor whenever an Antigravity workspace opens the repository.

---

## 3. Actual Source-Code Directory Structure

```text
├── AGENTS.md                           # Always-loaded workspace instructions for Antigravity
├── .agents/rules/
│   ├── hyperspectral-science.md        # always_on scientific & anti-leakage rules
│   ├── development-workflow.md         # always_on coding, testing & review rules
│   └── data-integrity.md               # always_on raw-data preservation & storage rules
├── app.py                              # Streamlit interactive workbench (5 sequential sections)
├── data/
│   └── dataset_manifest.json           # Manifest for 3 metadata CSVs + 6 verified acquisitions
├── docs/                               # Architecture, methodology, reconstruct, handoff & onboarding
├── diagnostics/
│   ├── task_6_1_wheat_septoria_report.md
│   ├── roi_mapping/                    # Audits 1, 2, Final Evidence & Task 6.2 landmark QC
│   ├── acquisition/                    # Task 6.3A/B, 6.6B, 6.6B-R1 scripts, logs & JSON validations
│   ├── multidate/                      # Task 6.4 longitudinal & calibration audits + plots
│   └── provenance/                     # Task 6.5 official paper provenance & author_questions.md
├── sample_data/                        # Lightweight synthetic GeoTIFF fixtures (tracked in Git)
│   ├── multiband_drone_cube.tif
│   └── drone_bands/
├── scripts/
│   └── reconstruct_dataset.py          # Portable CLI wrapping wheat_septoria_reconstruct.py
├── src/
│   ├── data/                           # cube.py, envi_loader.py, image_loader.py, validators.py, wavelength_parser.py
│   ├── preprocessing/                  # inspection.py, quality.py, bad_bands.py, smoothing.py, normalization.py, pipeline.py
│   ├── vegetation/                     # wavelength_selection.py, indices.py, masking.py
│   ├── features/                       # spectral_features.py, red_edge.py, index_features.py, feature_matrix.py, validation.py, dimensionality.py
│   └── datasets/                       # base.py, label_schema.py, annotations.py, dataset_validation.py, splitting.py, eschikon.py,
│                                       # wheat_septoria.py, wheat_septoria_integrity.py, wheat_septoria_coordinates.py,
│                                       # wheat_septoria_multidate.py, wheat_septoria_reconstruct.py
└── tests/                              # 23 test_*.py suites (137 pytest items)
```

*(Excluded local directories via [.gitignore](../.gitignore): `minor project data/` (`~111 GB` raw acquisitions) and legacy `Hyperspectral_image/` sandbox.)*

---

## 4. Important Modules and Responsibilities

| Layer | Module | Primary Symbols & Responsibility |
| :--- | :--- | :--- |
| **Data** | `src/data/cube.py` | `HyperspectralCube` `(H, W, B)` container, metadata, `radiometric_status`, ascending nanometer bounds |
| **Data** | `src/data/image_loader.py` | `load_multiband_tiff`, `load_band_folder`, `load_uploaded_band_files`, `create_synthetic_cube` |
| **Data** | `src/data/envi_loader.py` | `EnviHeader`, `BinaryPayloadInspection`, `parse_envi_header`, `inspect_envi_binary`, `load_envi_cube` (`np.memmap`) |
| **Data** | `src/data/validators.py` | `validate_file_path` (blocks `.jpg`/`.png`/RGB), `validate_band_files`, `validate_wavelengths`, `validate_cube` |
| **Data** | `src/data/wavelength_parser.py` | `parse_wavelength_from_filename`, `parse_and_sort_band_files` |
| **Prep** | `src/preprocessing/inspection.py` | `BandStatistics`, `CubeInspectionReport`, `inspect_cube` |
| **Prep** | `src/preprocessing/quality.py` | `QualitySeverity`, `QualityIssue`, `QualityReport`, `assess_cube_quality` |
| **Prep** | `src/preprocessing/bad_bands.py` | `BadBandsResult`, `detect_bad_bands`, `remove_bad_bands` |
| **Prep** | `src/preprocessing/smoothing.py` | `SpectralSmoothingConfig`, `validate_smoothing_parameters`, `apply_savitzky_golay_smoothing` (`axis=2`) |
| **Prep** | `src/preprocessing/normalization.py` | `NormalizationMethod`, `normalize_cube` (tags `is_radiometric_reflectance=False`) |
| **Prep** | `src/preprocessing/pipeline.py` | `RadiometricStatus`, `PreprocessingConfig`, `PreprocessingResult`, `handle_invalid_values`, `PreprocessingPipeline` |
| **Veg** | `src/vegetation/wavelength_selection.py` | `BandSelectionResult`, `find_nearest_band`, `extract_band_by_wavelength` |
| **Veg** | `src/vegetation/indices.py` | `IndexStatus`, `VegetationIndexResult`, `calculate_ndvi`/`ndre`/`gndvi`/`savi`/`pri`/`ndwi`, `calculate_index_suite` |
| **Veg** | `src/vegetation/masking.py` | `VegetationMaskResult`, `refine_mask_morphology`, `create_vegetation_mask`, `extract_vegetation_pixels` |
| **Features** | `src/features/spectral_features.py` | `FeatureMetadata`, `FeatureBlockResult`, `compute_spectral_summary_features`, `compute_first_derivative_features`, `compute_second_derivative_features`, `extract_spectral_features` |
| **Features** | `src/features/red_edge.py` | `compute_red_edge_slope`, `compute_reip`, `extract_red_edge_features` |
| **Features** | `src/features/index_features.py` | `extract_index_features` |
| **Features** | `src/features/feature_matrix.py` | `FeatureEngineeringConfig`, `FeatureMatrix`, `build_feature_matrix` |
| **Features** | `src/features/validation.py` | `FeatureQualityReport`, `validate_feature_matrix` |
| **Features** | `src/features/dimensionality.py` | `PCAMode`, `PCAResult`, `LeakageFreePCATransformer` |
| **Datasets** | `src/datasets/base.py`, `label_schema.py`, `annotations.py` | `SampleRecord`, `LabelledDataset`, `LabelGranularity`, `LabelSchema`, `inspect_annotation_csv` |
| **Datasets** | `src/datasets/dataset_validation.py`, `splitting.py`, `eschikon.py` | `validate_dataset`, `SplitStrategy`, `split_dataset`, `get_eschikon_provenance` |
| **Datasets** | `src/datasets/wheat_septoria_integrity.py` | `parse_wheat_septoria_metadata_tables`, `audit_wheat_septoria_integrity` |
| **Datasets** | `src/datasets/wheat_septoria_coordinates.py` | `VerificationStatus`, `map_group_leaf_coordinates`, `evaluate_independent_group_registration`, `assess_group_leaf_extraction_readiness` |
| **Datasets** | `src/datasets/wheat_septoria.py` | `load_wheat_septoria_dataset_with_report`, `load_record_cube`, `extract_leaf_pixel_spectra` (raises unless explicitly overridden) |
| **Datasets** | `src/datasets/wheat_septoria_multidate.py` | `discover_swir_acquisitions`, `audit_metadata_tables_strict`, `build_temporal_identity_audit`, `audit_date_coordinate_consistency`, `inspect_radiometric_calibration_readiness`, `assess_multidate_readiness` |
| **Datasets** | `src/datasets/wheat_septoria_reconstruct.py` | `parse_zip64_central_directory`, `stream_extract_zip_to_staging`, `check_storage_budget`, `reconstruct_acquisition` |

---

## 5. Existing Application Functionality (`app.py`)

`app.py` implements an interactive 5-section Streamlit pipeline **`[Implemented & Live HTTP Verified]`**:
1. **Section 1 — Hyperspectral Image Ingestion (`TASK 2`):** Loads multiband GeoTIFFs, single-band spectral TIFF folders (`sample_data/`), or parameterized synthetic vegetation cubes while strictly rejecting `.jpg`/`.png` previews.
2. **Section 2 — Data Inspection & Preprocessing (`TASK 3`):** Displays spatial/spectral/noise inspection summaries, anomaly classifications, bad-band exclusion, spectral Savitzky-Golay smoothing, numerical scaling options, and radiometric warnings.
3. **Section 3 — Vegetation Analysis & Canopy Masking (`TASK 4`):** Computes dynamic nearest-band vegetation indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`), explicit availability tables, and morphology-refined NDVI canopy masks with false-color visualizations.
4. **Section 4 — Feature Engineering (`TASK 5`):** Extracts masked `FeatureMatrix` blocks (stats, non-uniform derivatives, red-edge slope/REIP, flattened indices), runs `validate_feature_matrix`, and demonstrates leakage-safe PCA previews.
5. **Section 5 — Dataset & Labels (`TASK 6 / 6.1`):** Runs read-only Wheat Septoria directory/integrity auditing, displays `PARTIALLY_VERIFIED` coordinate diagnostics and `NO-GO` blockers, and runs group/plant/image-aware dataset splitting (`SplitStrategy`).

*Operational note:* Headless `streamlit run app.py --server.port 8599` returned HTTP `200 ok` on `/_stcore/health`. When full `111 GB` raw data exists locally under `WHEAT_SEPTORIA_DATA_DIR`, Section 5 scans local folders at initial load (the reason short-timeout `AppTest(default_timeout=20)` timed out without `--skip-binary-scan` deferral); when raw folders are absent on a fresh laptop, Section 5 degrades gracefully to `NOT_PRESENT_LOCALLY`.

---

## 6. Data-Loading Implementation

**Status:** **`[Implemented & Tested]`** ([tests/test_cube.py](../tests/test_cube.py), [tests/test_image_loader.py](../tests/test_image_loader.py), [tests/test_validators.py](../tests/test_validators.py), [tests/test_wavelength_parser.py](../tests/test_wavelength_parser.py), [tests/test_wheat_septoria_integration.py](../tests/test_wheat_septoria_integration.py)).

- **`HyperspectralCube`:** Always standardizes cubes in memory to `(height, width, bands)` (`float` or native `uint16`), sorts wavelengths strictly ascending in `nm`, clones safely to avoid mutating source arrays, and explicitly tracks `radiometric_status`.
- **GeoTIFF / Band Folders (`image_loader.py`):** Reads multiband TIFFs via `rasterio`/`tifffile` or sorts single-band spectral files by regex nanometer parsing (`450nm.tif`, etc.). Rejects `.jpg`/`.png` RGB formats unconditionally.
- **ENVI HySpex Loader (`envi_loader.py`):** Parses multiline `{ ... }` ENVI headers (`lines`, `samples`, `bands`, `data type`, `interleave`, `byte order`, `header offset`, `wavelength`, `data ignore value`, `acquisition date`, `description`) and maps `.hyspex` payloads via zero-copy `np.memmap` (`bil`, `bip`, `bsq`). Verifies exact byte length (`header_offset + lines * samples * bands * itemsize`), detects zero-filled or partial-zero corrupt capture lines (`BinaryPayloadInspection`), preserves native `uint16` `Raw DN`, and rejects visual preview `.jpg` files.

---

## 7. Preprocessing Implementation

**Status:** **`[Implemented & Tested]`** (`tests/test_inspection.py`, `test_quality.py`, `test_bad_bands.py`, `test_smoothing.py`, `test_normalization.py`, `test_pipeline.py`).

- **`inspect_cube()`:** Reports spatial dims, wavelength min/max/spacing uniformity, NaN/Inf/min/max/mean/std counts, and per-band spatial noise estimates.
- **`assess_cube_quality()`:** Classifies `ALL_NAN_BANDS`, `EXCESSIVE_NAN_BANDS`, `INF_VALUES_DETECTED`, `CONSTANT_BANDS`, `SUSPICIOUSLY_NOISY_BANDS`, and `UNSORTED_WAVELENGTHS` into `ERROR`/`WARNING`/`VALID`.
- **Bad-Band Removal & Spectral Smoothing:** Automatically flags NaN/constant/high-noise bands + user wavelength windows; applies Savitzky-Golay strictly along spectral `axis=2` so zero spatial blurring occurs.
- **Scaling Guardrail:** `normalize_cube` (`MINMAX`, `PER_BAND_MINMAX`, `STANDARDIZE`, `L2`) explicitly preserves numerical-only provenance (`is_radiometric_reflectance = False`) and warns against conflating normalized spectra with physical reflectance.

---

## 8. Vegetation Analysis

**Status:** **`[Implemented & Tested]`** (`tests/test_wavelength_selection.py`, `test_indices.py`, `test_masking.py`).

- **`find_nearest_band()`:** Matches target optical wavelengths (`670, 705, 800 nm`, etc.) within explicit `±Δλ` tolerance; missing coverage yields `IndexStatus.UNAVAILABLE` (e.g., `NDWI` on SWIR-lacking VNIR cubes) instead of silent wrong-band math.
- **Indices:** Safe zero-division `NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, and `NDWI` with valid-fraction/summary statistics (`compute_index_statistics`).
- **Canopy Masking:** NDVI threshold + `scikit-image` morphological cleanup (`opening`, `closing`, `remove_small_objects`, `remove_small_holes`) and exact `(N, 2)` `[row, col]` index export via `extract_vegetation_pixels()`. Masking identifies candidate green vegetation—never disease presence.

---

## 9. Feature Engineering

**Status:** **`[Implemented & Tested]`** (`tests/test_spectral_features.py`, `test_feature_matrix_and_validation.py`, `test_pca_dimensionality.py`).

- **Spectral, Red-Edge & Index Blocks:** Computes per-pixel statistics, first & second finite differences respecting non-uniform `Δλ`, parabolic red-edge slope & REIP (only when red-edge wavelengths cover the span cleanly), and masked 2D index values.
- **`FeatureMatrix` & Quality Validation:** Verifies strict row parity `X.shape[0] == coordinates.shape[0] == pixel_indices.shape[0] == int(mask.sum())` (`0` background leaks) and checks for NaN/Inf, constant columns, exact duplicates, and high pairwise collinearity (`validate_feature_matrix`).
- **`LeakageFreePCATransformer`:** Enforces `PCAMode.FIT_ON_TRAIN_ONLY` for supervised splits (fitting scaler/PCA parameters strictly on `X_train` before transforming `val`/`test`).

---

## 10. Dataset Integration (`src/datasets/`)

**Status:** **`[Implemented & Tested]`** on unit fixtures + **`[Verified on Local Raw Cubes]`** for Tasks `6.1`–`6.6B-R1`.

- **Generic Governance Core:** `LabelSchema` + `LabelGranularity` block invalid promotion of plot/leaf treatment labels into pixel lesion masks. `split_dataset()` supports `GROUP_STRATIFIED`, `SPATIAL_IMAGE_GROUP`, `TEMPORAL`, and `GENOTYPE_HOLDOUT` with programmatic zero-overlap checks (`zero_biological_group_leakage`, `zero_image_overlap`). `eschikon.py` provides a read-only schema adapter stub (`NOT_PRESENT_LOCALLY`).
- **Wheat Septoria Adapters:**
  - `wheat_septoria_integrity.py` parses semicolon-delimited `latin-1` `Data_description.csv`, `VNIR_data.csv`, and `SWIR_data.csv`, discovers sensor folders (`YYYYMMDD{VNIR|SWIR}`), audits `.hdr`/`.hyspex`/`.jpg`/leaf CSV counts, flags missing/zero/partial-zero/null-byte/out-of-bounds/misplaced files (`audit_wheat_septoria_directory`).
  - `wheat_septoria_coordinates.py` parses headerless `1`-based leaf CSVs `(col0, col1)`, applies candidate native mappings (`VNIR` unflipped `cube_col = (col1 - 1) + dc`; `SWIR` flipped `cube_col = 320 - col1 + dc`), fits `Otsu` centerlines on `L_0`/`L_2` while validating vertical `|dI/dy|` edges on held-out `L_1` (`evaluate_independent_group_registration`), and **hard-caps output at `VerificationStatus.PARTIALLY_VERIFIED` with `labelled_pixel_export_allowed = False`**.
  - `wheat_septoria.py` loads `SampleRecord` entries in `diagnostic_only` mode and explicitly raises on `extract_leaf_pixel_spectra()` unless a caller sets an unsafe override flag.
  - `wheat_septoria_multidate.py` implements longitudinal metadata/count-conflict checks (`audit_metadata_tables_strict`), pot-side vs `leaf_id` identity matrices (`build_temporal_identity_audit`), SWIR coordinate stability & tray-shift audits (`audit_date_coordinate_consistency`), bright-strip `SRS99` DN drift checks (`inspect_radiometric_calibration_readiness`), and the 7-category readiness verdict (`assess_multidate_readiness`).

---

## 11. Validation Framework

Multi-tier validation guarantees no corrupted cube, malformed annotation, or uncalibrated assumption enters silently:
1. **Input Format Gate:** `validate_file_path()` + `load_envi_cube()` reject `.jpg`/`.png`/RGB inputs immediately.
2. **Structural & Binary Scan:** Exact `.hyspex` byte length (`header_offset + L*S*B*2`) and `inspect_envi_binary()` line scanning detect zero-filled/truncated scans without loading entire `609 MB` VNIR cubes into RAM.
3. **Disjoint Landmark Registration QC:** Separates fitting (`F`) and held-out validation (`V`) leaves plus horizontal ambiguity (`AMBIGUOUS` when vertical width span is flat) and worst-case tray contamination thresholds.
4. **Reconstruction Validation:** Live Dataverse MD5 comparison + streaming wire `MD5` + ZIP64 entry `CRC32` + uncompressed-byte parity + full `audit_wheat_septoria_integrity(..., scan_binary_payloads=True)`.
5. **Split & Feature Leakage Checks:** Programmatic assertions verify disjoint `pot_id`/`plant_id`/`source_image_id` sets and `X_train`-only PCA fitting.

---

## 12. Existing Automated Tests

- **Location:** `tests/` — `23` `test_*.py` modules containing `137` self-contained pytest cases using deterministic numpy arrays, synthetic GeoTIFFs (`sample_data/`), and `tmp_path` fixtures (zero dependency on the `111 GB` external dataset).
- **Latest Verified Execution (after final push & handoff audit):** **`137 passed, 0 failed, 0 skipped`** (`10` pre-existing warnings from `rasterio` `NotGeoreferencedWarning` and `tifffile` `DeprecationWarning` on synthetic fixtures).

<details>
<summary>Complete 23-file test inventory (124 named test functions / 137 collected parametrized items)</summary>

| Test Suite | Named Cases | Coverage |
| :--- | :---: | :--- |
| `test_cube.py`, `test_image_loader.py`, `test_validators.py`, `test_wavelength_parser.py` | 36 | Cube model, TIFF/folder/uploaded loaders, RGB rejection, filename wavelengths |
| `test_inspection.py`, `test_quality.py`, `test_bad_bands.py`, `test_smoothing.py`, `test_normalization.py`, `test_pipeline.py` | 24 | Quality diagnostics, bad bands, axis-2 SavGol, scaling flags, pipeline orchestration |
| `test_wavelength_selection.py`, `test_indices.py`, `test_masking.py` | 20 | Nearest-band tolerance, 6 indices + availability, NDVI masking & coords |
| `test_spectral_features.py`, `test_feature_matrix_and_validation.py`, `test_pca_dimensionality.py` | 13 | Non-uniform derivatives, REIP/red-edge, `FeatureMatrix` parity, `LeakageFreePCATransformer` |
| `test_datasets_and_labels.py`, `test_dataset_validation_and_splitting.py` | 10 | Schemas, label granularity guards, `SplitStrategy` zero-leakage partitions |
| `test_wheat_septoria_integration.py`, `test_task_6_2_registration_and_readiness.py`, `test_wheat_septoria_multidate.py`, `test_stream_vnir_acquire.py`, `test_dataset_reconstruction.py` | 21 | ENVI `BIL`/`memmap`, integrity audit, disjoint landmark QC, multidate checks, ZIP64 parser/MD5/manifest/CLI |

</details>

---

## 13. Current Dataset Inventory (Reconstructible Profile — Task 6.6B-R1)

All `6` verified acquisitions originate from `doi:10.57745/WVP0FJ` (`Data_description.csv`, `VNIR_data.csv`, `SWIR_data.csv` + sensor archives totaling **`110,969,355,919` bytes / `110.97 GB` uncompressed**; excluded from Git):

| Acquisition ID | Sensor | Date (`dpi`) | File ID & Official MD5 | Extracted Size | Clean / Total Groups | Key Audit Findings |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `20210311VNIR` | VNIR | `2021-03-11` (`-1`) | `349086` (`376e6a...`) | `55.58 GB` | `82 / 96` (`92` dirs) | `4` missing (`18,21,22,23_G`), `6` zero-fill, `5` partial-zero, `13` null-byte CSVs, `32_G` misplaced |
| `20210311SWIR` | SWIR | `2021-03-11` (`-1`) | `398058` (`7ad4e3...`) | `6.81 GB` | `93 / 96` | `18_D` misplaced in `18_G/`; `SWIR_data.csv` swaps `G/D` on `Pot 13` & `Pot 25` |
| `20210320SWIR` | SWIR | `2021-03-20` (`8`) | `398071` (`920eae...`) | `5.11 GB` | `72 / 72` | Clean binaries/CSVs (Task 6.3B) |
| `20210324SWIR` | SWIR | `2021-03-24` (`12`) | `398069` (`1ca4b3...`) | `4.26 GB` | `60 / 60` | Clean binaries/CSVs (Task 6.3B) |
| `20210324VNIR` | VNIR | `2021-03-24` (`12`) | `361481` (`095c20...`) | `36.66 GB` | `60 / 60` (`352` files) | Acquired & validated Task 6.6B-R1 via single-pass ZIP64 streaming (`0` defects) |
| `20210330SWIR` | SWIR | `2021-03-30` (`18`) | `398070` (`b0ad31...`) | `2.55 GB` | `36 / 36` | Clean binaries/CSVs; `0/36` pass horizontal ROI QC (`0.75 mm/px` ambiguity) |

*(Note: Another `14` unacquired dates exist upstream in `diagnostics/acquisition/archive_inventory.csv`, totaling `>600 GB`; only the 6 locally verified acquisitions above belong to `data/dataset_manifest.json`.)*

---

## 14. Acquisition and Validation Implementation

- **Engine & CLI (`[Implemented & Verified on macOS]`):** `src/datasets/wheat_septoria_reconstruct.py` + `scripts/reconstruct_dataset.py` + `data/dataset_manifest.json`.
  - `--list` lists manifest entries without network I/O.
  - `--verify-only` checks existing local folders using `audit_wheat_septoria_integrity` and `load_envi_cube` (`36/36` verified cleanly on `20210330SWIR`).
  - Live download paths pre-check disk reserve via `os.statvfs` (**note `[Documented / Untested on Native Windows]`**: native `nt` lacks `os.statvfs`; use Linux/macOS/WSL2 or swap to `shutil.disk_usage`), inspect ZIP64 Central Directory sizes via HTTP `Range`, stream into `_staging_<id>/` with full-wire `MD5` and `CRC32` checks, commit atomically, and save JSON manifests.

---

## 15. Current Scientific Readiness (Readiness Matrix `A–G`)

| Code | Capability | Status | Evidence Summary |
| :---: | :--- | :---: | :--- |
| **A** | Temporal biological identity (`pot`/`plant`) | **`CONDITIONALLY READY`** | `36` `G`-side pot-sides (`Pots 13..48`) span all 4 SWIR dates with zero genotype/treatment conflicts (`pot_id`/`plant_id` grouping mandatory). |
| **B** | Physical cross-date leaf identity (`L1/L2/L3`) | **`NOT READY`** | `0/276` verified; `35.3 px` median tray shifts (max `100.9 px`), `17` non-monotonic scans (+ `2` in `20210324VNIR`), `POT21_G` swaps. |
| **C** | Geometric leaf ROI coordinate registration | **`NOT READY`** | MATLAB anchors omitted; only `12/264` SWIR (`4.5%`) & `22/96` baseline VNIR pass disjoint QC at `PARTIALLY_VERIFIED` (`0` eligible for ML pixel export). |
| **D** | Radiometric calibration (Raw DN -> Reflectance) | **`NOT READY`** | Dark-subtracted Raw DN + uncalibrated in-scene `SRS99` top strip exist, but $R_{\text{panel}}(\lambda)$, ROI bounds, and MATLAB scripts are missing (`~2.3–2.5%` bright-strip DN drift observed). |
| **E** | Exploratory temporal spectral analysis | **`CONDITIONALLY READY`** | `261/264` SWIR + `60/60` `12 dpi` VNIR intact strictly for acquisition QC / stationary target drift diagnostics. |
| **F** | Supervised leaf-level ML | **`NOT READY` (`NO-GO`)** | Blocked by `C`, `B`, `D`, and missing dated symptom severity labels. |
| **G** | Pixel-level disease / lesion classification | **`NOT READY` (`NO-GO`)** | Zero pixel-level lesion masks exist anywhere in `doi:10.57745/WVP0FJ`. |

---

## 16. Known Limitations

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) for full details:
1. Missing MATLAB crop anchors (`dc`, `306` vs `307` SWIR cols discrepancy vs paper).
2. Unverified physical leaf correspondence (`L1/L2/L3` re-mounting shifts and rank swaps) + destructive sampling removals (`4, 7, 10, 14, 17 dpi`).
3. Uncalibrated dark-subtracted Raw DN (`~2.5%` cross-date drift; SWIR `data ignore value = 16383` absent vs `~0.011%` values at `65535`).
4. No per-date symptom severity scores, qPCR confirmations, or pixel lesion masks; static `Confidence level` overlaps early senescence (even on `19` mock controls).
5. Upstream baseline corruption in `20210311VNIR`, misplaced `18_D` in `20210311SWIR`, and `-1/4/7 dpi` `G/D` swaps in `SWIR_data.csv` (all audited, never mutated on disk).

---

## 17. Development Workflow

1. Follow [.agents/rules/development-workflow.md](../.agents/rules/development-workflow.md) and [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md): **inspect existing code first**, preserve stable public APIs, work in scoped sequential tasks.
2. Add synthetic / `tmp_path` unit tests in `tests/` for any code modification; keep `pytest` runnable without downloading `111 GB`.
3. Never mutate local raw data or disable guardrails (`PARTIALLY_VERIFIED`, `fit_on_train_only`, group-based splits).
4. Cross-check docs and run `pytest -v` before committing to `main`.

---

## 18. Completed Task History (Tasks 1 – 6.6B-R1)

Concise milestone map (full metrics in [PROJECT_HISTORY.md](PROJECT_HISTORY.md)):
- **Tasks 1–2:** `HyperspectralCube`, GeoTIFF/folder ingestion, RGB rejection, initial UI.
- **Task 3:** Quality diagnostics, bad-band masking, spectral-only SavGol smoothing, scaling flags, `PreprocessingPipeline`.
- **Task 4:** Dynamic nearest-wavelength selection, 6 vegetation indices, NDVI canopy masking + `[row, col]` coords.
- **Tasks 5 & 5.1:** Spectral/derivative/REIP features, 1:1 `FeatureMatrix` alignment checks, `LeakageFreePCATransformer`.
- **Task 6 & ROI Audits (`1`, `2`, `Final`):** Generic dataset/split governance + forensic proof of VNIR crop & SWIR horizontal flip (`rot90` `.jpg`, `r=0.99934`).
- **Task 6.1:** Real `-1 dpi` Wheat Septoria integration (`172/192` clean groups, `diagnostic_only`).
- **Task 6.2:** Disjoint landmark registration (`Otsu` on `L_0`/`L_2` vs gradient edges on held-out `L_1`) -> `NO-GO`.
- **Tasks 6.3A & 6.3B:** `40`-archive inventory + sequential MD5-verified acquisition of `8, 12, 18 dpi` SWIR (`168/168` clean).
- **Task 6.4:** 4-date SWIR audit (`0/276` verified leaf tracking, `12/264` `PARTIALLY_VERIFIED`, `~2.5%` DN drift, `A–G` matrix).
- **Task 6.5:** *Data in Brief* (`10.1016/j.dib.2025.111404`) provenance resolution & [author_questions.md](../diagnostics/provenance/author_questions.md).
- **Tasks 6.6B & 6.6B-R1:** Initial storage-gate `STOP` -> revised `60 GB` / `5 GB` single-pass HTTPS streaming ZIP64 acquisition & validation of `2021-03-24` VNIR (`12 dpi`, `60/60` clean, `36.661 GB`, MD5 `095c20cd484ba6c4e6c27276944219f7`).
- **GitHub Sync & Handover:** Repo published on `manavd005/hyperspectral-imaging` (`main`), `137/137` tests passing, CLI reconstruction + persistent `AGENTS.md`/`.agents/rules/` framework installed.

---

## 19. Next Development Priorities

Detailed roadmap lives in [NEXT_STEPS.md](NEXT_STEPS.md):
1. **Multimodal VNIR+SWIR QC Audit (`12 dpi` vs `-1 dpi`):** Compare `20210324VNIR` (`60/60` clean, `0.28 mm/px`) against `20210311VNIR` and paired `SWIR` (`20210324SWIR` / `20210311SWIR`) for disjoint ROI sharpness and `SRS99` bright-strip Raw DN drift (**non-training diagnostic**).
2. **Author Resolution (PI / User Action):** Send/resolve [diagnostics/provenance/author_questions.md](../diagnostics/provenance/author_questions.md) regarding MATLAB crop anchors, $R_{\text{panel}}(\lambda)$ / `SRS99` bounds, physical leaf tagging, and severity scores.
3. **Alternative Calibrated Dataset Audit:** Evaluate well-documented calibrated crop/disease hyperspectral datasets via `src/datasets/` (`base.py`, `label_schema.py`, `dataset_validation.py`, `splitting.py`) before training HybridSN or leaf/pixel classifiers.
4. **Cross-Platform Utility Improvement (Optional):** Replace POSIX-only `os.statvfs` in `check_storage_budget()` with `shutil.disk_usage()` fallback for native Windows (`nt`) compatibility.
