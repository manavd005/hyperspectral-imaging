# Project Development History (Task 1 through Task 6.6B-R1)

Complete chronological log of engineering milestones, audits, acquisitions, and verified test states recorded up to repository handover.

---

## Task 1–2 — Core Cube Abstraction & Hyperspectral Image Ingestion
- **Objective:** Establish unified `(height, width, bands)` representation and strictly spectral (non-RGB) ingestion.
- **Completed:** Implemented `HyperspectralCube`, GeoTIFF/single-band TIFF loaders (`rasterio`, `tifffile`), wavelength filename parser (`wavelength_parser.py`), domain validators refusing `.jpg`/`.png`/RGB inputs, lightweight `sample_data/` GeoTIFF fixtures, and initial Streamlit UI sections.
- **Key Files:** `src/data/cube.py`, `src/data/image_loader.py`, `src/data/validators.py`, `src/data/wavelength_parser.py`, `tests/test_cube.py`, `tests/test_image_loader.py`, `tests/test_validators.py`, `tests/test_wavelength_parser.py`.
- **Status:** **PASS**

## Task 3 — Inspection, Quality Diagnostics & Spectral Preprocessing Pipeline
- **Objective:** Inspect cube health cleanly and build a non-destructive preprocessing orchestrator.
- **Completed:** Spatial/spectral/numerical inspection (`inspection.py`), categorized anomaly checks (`quality.py`), automated + custom bad-band masking (`bad_bands.py`), 1D spectral-only Savitzky-Golay smoothing (`smoothing.py`), mathematical normalization explicitly separated from reflectance calibration (`normalization.py`), and `PreprocessingPipeline` preserving original cube & `RadiometricStatus`.
- **Key Files:** `src/preprocessing/*`, `tests/test_inspection.py`, `tests/test_quality.py`, `tests/test_bad_bands.py`, `tests/test_smoothing.py`, `tests/test_normalization.py`, `tests/test_pipeline.py`.
- **Status:** **PASS**

## Task 4 — Wavelength-Aware Vegetation Indices & Canopy Masking
- **Objective:** Compute agronomic spectral indices dynamically by wavelength and isolate candidate canopy pixels without conflating canopy with health.
- **Completed:** Dynamic nearest-wavelength matcher (`wavelength_selection.py`), safe zero-division indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`) with explicit availability audits (`indices.py`), NDVI canopy thresholding + `scikit-image` morphological cleanup + exact `(N, 2)` `[row, col]` coordinate extraction (`masking.py`).
- **Key Files:** `src/vegetation/*`, `tests/test_wavelength_selection.py`, `tests/test_indices.py`, `tests/test_masking.py`. *(Historical `README.md` snapshot recorded `89` passing tests at completion of Task 4.)*
- **Status:** **PASS**

## Task 5 & 5.1 — Feature Engineering & Leakage/Coordinate Audit
- **Objective:** Engineer spectral/derivative/red-edge feature matrices and audit 1:1 pixel alignment and PCA leakage guards.
- **Completed:** Implemented spectral summary & non-uniform derivatives (`spectral_features.py`), red-edge slope & REIP (`red_edge.py`), flattened index features (`index_features.py`), verified `FeatureMatrix` (`feature_matrix.py`), feature quality diagnostics (`validation.py`), and `LeakageFreePCATransformer` (`dimensionality.py`). Task 5.1 verified exact equality between `FeatureMatrix.X.shape[0]`, valid mask pixel counts, and source pixel positions.
- **Key Files:** `src/features/*`, `tests/test_spectral_features.py`, `tests/test_feature_matrix_and_validation.py`, `tests/test_pca_dimensionality.py`.
- **Status:** **PASS**

## Task 6 & ROI Diagnostic Audits (Audit 1, Audit 2, Final Evidence Audit)
- **Objective:** Evaluate candidate agricultural datasets (`Wheat Septoria`, `Eschikon`), design leakage-resistant dataset/split abstractions, and independently investigate Wheat Septoria leaf CSV ROI geometry.
- **Completed:**
  - Built dataset schemas, validation, and group/plant/image/temporal/genotype splitting (`src/datasets/base.py`, `label_schema.py`, `annotations.py`, `dataset_validation.py`, `splitting.py`, `eschikon.py`).
  - Conducted three progressive ROI forensic audits under `diagnostics/roi_mapping/`: proved baseline VNIR `781`-col crop (`cube_col = (col1 - 1) + dc`, `dc ~ 95..120 px`), SWIR `307`-col horizontally flipped crop (`cube_col = 320 - col1 + dc`, `dc ∈ [-13, 0]`, linked to `jpg = rot90`), and discovered upstream VNIR `G`-side corrupt captures (`09_G..26_G`).
- **Key Files:** `tests/test_datasets_and_labels.py`, `tests/test_dataset_validation_and_splitting.py`, `diagnostics/roi_mapping/`.
- **Status:** **PASS** (Mappings classified strictly **`PARTIALLY_VERIFIED`**).

## Task 6.1 — Real Wheat Septoria Baseline Integration (`2021-03-11`, `-1 dpi`)
- **Objective:** Integrate ENVI `.hdr` + `.hyspex` binary loader, metadata parser, binary integrity scanner, and coordinate QC into `src/`.
- **Completed:** Built `src/data/envi_loader.py`, `src/datasets/wheat_septoria_integrity.py`, `src/datasets/wheat_septoria_coordinates.py`, `src/datasets/wheat_septoria.py`, and Section 5 of `app.py`. Audited `192` baseline groups -> **`172` clean** (`77` VNIR, `95` SWIR), `20` rejected, **`467` clean leaf records** (`229` infected / `238` healthy) preserved in `diagnostic_only` mode.
- **Key Files:** `diagnostics/task_6_1_wheat_septoria_report.md`, `tests/test_wheat_septoria_integration.py`.
- **Status:** **PASS**

## Task 6.2 — Independent Landmark Registration & Leaf Extraction Readiness Audit
- **Objective:** Replace circular overlap checks with disjoint fitting (`Otsu` centerlines on `L_0/L_2`) vs held-out validation (`|dI/dy|` gradient edges on `L_1`) and worst-case tray contamination gates.
- **Completed:** Evaluated all `192` baseline groups / `495` leaf CSVs: **`22/96` VNIR** and **`4/96` SWIR** passed disjoint landmark checks at `PARTIALLY_VERIFIED` (`0` eligible for pixel ML export); emitted **`NO-GO`** verdict on single-date `-1 dpi` supervised ML.
- **Key Files:** `diagnostics/roi_mapping/task_6_2/task_6_2_report.md`, `tests/test_task_6_2_registration_and_readiness.py`.
- **Status:** **PASS**

## Task 6.3A & 6.3B — Post-Inoculation Inventory, Storage Feasibility & Controlled 3-Date SWIR Acquisition
- **Objective:** Catalog all `40` repository files (`18` dates) under `doi:10.57745/WVP0FJ` against local `~35 GB` conservative SSD space, then acquire three SWIR post-inoculation dates sequentially maintaining `>= 10 GB` reserve.
- **Completed:**
  - Cataloged full Dataverse inventory (`diagnostics/acquisition/archive_inventory.csv`, `storage_scenarios.json`, `task_6_3a_inventory.md`).
  - Sequentially acquired, MD5-verified, extracted, integrity-validated, and zip-cleaned:
    - `2021-03-20` (`8 dpi`, file `398071`, `3,533,622,676 B` MD5 `920eae...` -> `5,107,129,213 B`): **`72/72` clean**.
    - `2021-03-24` (`12 dpi`, file `398069`, `2,961,134,996 B` MD5 `1ca4b3...` -> `4,255,977,987 B`): **`60/60` clean**.
    - `2021-03-30` (`18 dpi`, file `398070`, `1,775,103,546 B` MD5 `b0ad31...` -> `2,552,908,991 B`): **`36/36` clean**.
  - **Combined Post-Inoculation Result:** **`168/168` clean SWIR groups** (`0` defects), net added `11,916,016,191 B`, ending at `23.084 GB` conservative non-purgeable (`37.129 GB` `statvfs`). Test suite: **`126 passed`**.
- **Key Files:** `diagnostics/acquisition/controlled_swir_acquire.py`, `task_6_3b_report.md`, `validation_202103{20,24,30}SWIR.json`.
- **Status:** **PASS**

## Task 6.4 — Multi-Date SWIR Annotation Consistency & Calibration Readiness Audit
- **Objective:** Evaluate longitudinal biological tracking, coordinate consistency, spectral QC, and calibration readiness across `-1, 8, 12, 18 dpi`.
- **Completed:** Built `src/datasets/wheat_septoria_multidate.py` and audited `276` distinct `leaf_id`s across `264` SWIR scans: `94` leaves (`36` `G`-side pot-sides) span all 4 dates, `107` partial, `75` single-date, `0/276` verified physical leaf tracking (`35.3 px` median tray shift, `17` non-monotonic scans, `POT13`/`POT25` `G/D` table swaps), `12/264` `PARTIALLY_VERIFIED` coordinate fits, `~2.5%` bright-strip Raw DN drift, and `NO-GO` readiness matrix (`A–G`).
- **Key Files:** `diagnostics/multidate/*`, `tests/test_wheat_septoria_multidate.py`. Test suite: **`132 passed`**.
- **Status:** **PASS**

## Task 6.5 — Original Dataset Provenance & Experimental Protocol Investigation
- **Objective:** Inspect official *Data in Brief* (`10.1016/j.dib.2025.111404` / `PMC11919375`) and `doi:10.57745/WVP0FJ` sources for cropping, calibration, leaf tracking, and disease labels.
- **Completed:** Verified MATLAB R2021a reframing (`1370×781` VNIR, paper `420×306` vs `307` SWIR CSV cols), SWIR `.jpg = rot90(994 nm, k=1)` (`r = 0.99934`), internal HySpex dark-current subtraction (`Number of background = 200`), in-scene `SRS99` panel (`I_0`), destructive leaf sampling (`4, 7, 10, 14, 17 dpi`), senescence overlap explaining static `Confidence level`, and remaining author questions (`author_questions.md`, not sent). Test suite: **`132 passed`**.
- **Key Files:** `diagnostics/provenance/*`.
- **Status:** **PASS**

## Task 6.6B — Controlled VNIR Acquisition (`2021-03-24`, `12 dpi`) Pre-Gate Stop
- **Objective:** Acquire `2021-03-24` VNIR only if space fits archive + extracted + `10 GB` reserve.
- **Completed:** Available space (`53.423 GB` `statvfs`) fell short of `25.825 + 34.529 + 10.000 = 70.354 GB`. Enforced mandatory **`STOP`** prior to download. Test suite: **`132 passed`**.
- **Key Files:** `diagnostics/acquisition/task_6_6b_report.md`, `task_6_6b_storage_gate_stop.json`.
- **Status:** **`STOPPED`** (safely blocked; `10 GB` reserve untouched).

## Task 6.6B-R1 — Revised Storage Gate & Controlled VNIR Acquisition (`2021-03-24`, `12 dpi`)
- **Objective:** Acquire and validate **only** `2021-03-24` VNIR (`12 dpi`) under revised `60 GB` max consumption / `5 GB` minimum reserve authorization.
- **Completed:**
  - Verified live metadata for `Data/VNIR/20210324.zip` (`file_id = 361481`, compressed size `25,825,260,883` bytes, official MD5 `095c20cd484ba6c4e6c27276944219f7`).
  - Inspected live ZIP64 Central Directory (`413` entries, exact uncompressed size **`36,660,556,309` bytes**), showing standard download + extract (`62.486 GB`) exceeded the `60 GB` cap, whereas **single-pass HTTPS streaming ZIP64 extraction** into staging peaked strictly at `36.661 GB` (`<< 60 GB`).
  - Streamed all `25,825,260,883` bytes, verified **full-stream MD5 `095c20cd484ba6c4e6c27276944219f7`**, extracted and CRC32-verified all **`352` files** (`60` `.hdr`, `60` `.hyspex`, `60` `.jpg`, `172` leaf CSVs) across **`60` groups**, validated **`60/60` clean integrity groups** and representative `load_envi_cube` reads (`(1370, 1024, 216)`, `uint16`, `411.36–993.17 nm`).
  - Minimum observed free space: **`28.118 GB`**; final available space: **`28.126 GB`** (`~28.106 GB` via `df -k`) — `>> 5 GB` reserve maintained throughout. No other date or sensor acquired.
- **Validation & Testing:** Added `tests/test_stream_vnir_acquire.py` (`2` tests); full suite **`134 passed, 0 failed, 0 skipped`** (`10` warnings).
- **Key Files:** `diagnostics/acquisition/stream_vnir_acquire.py`, `validation_20210324VNIR.json`, `task_6_6b_r1_report.md`, `tests/test_stream_vnir_acquire.py`.
- **Status:** **`PASS`**

## Master Task — GitHub Synchronization, Reproducible Manifest & Handover
- **Objective:** Turn the local workspace into a portable, self-contained public repository (`manavd005/hyperspectral-imaging`, `main`) with full architecture/science docs, `.gitignore` data protection, and CLI reconstruction tooling (`data/dataset_manifest.json`, `scripts/reconstruct_dataset.py`).
- **Validation & Testing:** Verified `137 passed, 0 failed, 0 skipped` (`+3` tests in `tests/test_dataset_reconstruction.py`).
