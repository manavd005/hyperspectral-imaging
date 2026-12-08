# Task 6.1 — Real Wheat Septoria Dataset Integration Deliverables

## 1. Dataset Integration Report
- **Dataset Root:** `minor project data/` (`20210311VNIR/`, `20210311SWIR/`, `dataverse_files/`)
- **ENVI/HySpex Loader (`src/data/envi_loader.py`):**
  - Parses `.hdr` headers into `EnviHeader` (`samples`, `lines`, `bands`, `data_type`, `interleave`, `header_offset`, `byte_order`, `wavelengths`, `data_ignore_value`, `acquisition_date`, `sensor_id`, `pixel_size_x/y`).
  - Loads BIL little-endian `uint16` (and BSQ/BIP) `.hyspex` binaries via `np.memmap` into native `(lines, samples, bands)` `HyperspectralCube` instances preserving `Raw DN (Digital Numbers; not reflectance)`.
  - Explicitly verifies binary byte size (`header_offset + lines * samples * bands * itemsize`), detects all-zero/partial-zero lines, and refuses `.jpg`/`.jpeg`/`.png` preview files.
  - Verified native cubes (`01_D`):
    - **VNIR:** shape `(1370, 1024, 216)`, dtype `uint16` (`<u2`), wavelengths `411.36–993.17 nm` (`216` bands), `data ignore value = 4095`, `header offset = 3,547,136` bytes.
    - **SWIR:** shape `(420, 320, 256)`, dtype `uint16` (`<u2`), wavelengths `964.18–2494.39 nm` (`256` bands), `data ignore value = 16383`, `header offset = 1,974,272` bytes.
- **Metadata Integration (`src/datasets/wheat_septoria_integrity.py`, `src/datasets/wheat_septoria.py`):**
  - Integrates `Data_description.csv`, `VNIR_data.csv`, and `SWIR_data.csv` (latin-1 `;`-delimited, handling `G [5]` / `D [6]` headers for `dpi = -1`).
  - Clean dataset load (`diagnostic_only`, full binary scan): **`467` clean leaf records** across **`172` clean source images** (`77` VNIR + `95` SWIR), **`257` unique biological leaves** (`POT{pot:02d}_{side}_L{leaf}`), **`95` unique `plant_id`s**, `2` genotypes (`EPO_67`, `EPO_68`), **`229` `infected` / `238` `healthy`** (`imbalance_ratio = 1.04`, `0` validation errors/warnings via `validate_dataset()`).
  - Splitting via `SplitStrategy.GROUP_STRATIFIED` grouped by `plant_id`: `zero_biological_group_leakage = True`, `zero_image_overlap = True`; single-date `TEMPORAL` and 3-way `GENOTYPE_HOLDOUT` explicitly raise `SplitError`.

## 2. File-Integrity Report (`audit_wheat_septoria_integrity`)
- **Total expected groups audited (`dpi = -1`):** `192` (`96` VNIR + `96` SWIR)
- **Valid clean groups:** `172` (`77` VNIR + `95` SWIR)
- **Rejected problematic groups (`20`):**
  - **Missing VNIR group directories (`4`):** `VNIR:18_G`, `VNIR:21_G`, `VNIR:22_G`, `VNIR:23_G`
  - **Missing `.hdr` files (`6`):** `VNIR:17_G`, `VNIR:20_G`, `VNIR:24_G`, `VNIR:26_G`, `VNIR:32_G`, `SWIR:18_D`
  - **Missing `.hyspex` binaries (`3`):** `VNIR:24_G`, `VNIR:32_G`, `SWIR:18_D`
  - **All-zero `.hyspex` payloads (`6`):** `VNIR:15_G`, `VNIR:17_G`, `VNIR:19_G`, `VNIR:20_G`, `VNIR:25_G`, `VNIR:26_G`
  - **Partial-zero `.hyspex` payloads (`5`):** `VNIR:09_G`, `VNIR:10_G`, `VNIR:13_G`, `VNIR:14_G`, `VNIR:16_G`
  - **Null-byte leaf CSVs:** `13` files rejected cleanly
  - **Missing annotation CSVs vs count table:** `10` cases flagged
  - **Misplaced files detected (`7`):** `SWIR/18_G/18_D.{hdr,hyspex,jpg}` and `VNIR/31_G/32_G.{hdr,hyspex,jpg,leaf1.csv}`
- **Three Missing-Header VNIR Groups (`17_G`, `20_G`, `26_G`):** All three contain `609,591,296`-byte `.hyspex` files whose payloads after byte `3,547,136` are **100% zero-filled (`0/1370` non-zero lines)**, plus null-byte CSVs (`17_G`, `26_G`) or no CSVs (`20_G`). None are recoverable or classified as valid/healthy samples.

## 3. Annotation Mapping Report (`src/datasets/wheat_septoria_coordinates.py`)
- Separate explicit configs: `create_vnir_transform_config()` (`781`-px unflipped crop, `cube_row = col0 - 1`, `dc_range=(90, 125)`) and `create_swir_transform_config()` (`307`-px horizontally flipped crop, `cube_row = col0 - 1`, `cube_col = 320 - col1 + dc`, `dc_range=(-13, 0)`).
- Three-way coordinate separation on every record: `original_coords` (untouched raw `(col0, col1)`), `transformed_coords` (`(cube_row, cube_col)`), and `valid_extracted_coords` (empty unless `allow_labelled_pixel_export=True` and QC passes).
- Default mode is `CoordinateTransformMode.DIAGNOSTIC_ONLY` (`pixel_extraction_allowed=False`); all mappings are explicitly tagged **`VerificationStatus.PARTIALLY_VERIFIED`** (never `"VERIFIED"`), and `extract_leaf_pixel_spectra()` refuses pixel export for diagnostic/uncalibrated/QC-failed samples.
- Verified sample run (`per_image_geometric_fit`, `5` groups/sensor): `SWIR 01_G` (`dc = 0, rmse = 0.602 px`), `SWIR 01_D` (`dc = -3, rmse = 0.7186 px`), all tagged `PARTIALLY_VERIFIED`.

## 4. Remaining Scientific Limitations
1. Single acquisition date (`2021-03-11`, `-1 dpi` pre-inoculation baseline) — cannot train or evaluate temporal progression or claim early disease detection.
2. Crop offsets remain `PARTIALLY_VERIFIED` (`VNIR ~95–120 px`, `SWIR -13..0 px`) because original crop window anchors are undocumented.
3. Cubes contain Raw DN (`uint16`), not reflectance calibrated against the Spectralon target.
4. Labels (`Infected` / `Non-infected`) are leaf-level treatments, not pixel lesion masks.
5. `19` VNIR `G`-side groups (`09_G–26_G` plus misplaced `32_G`) and `1` SWIR group (`18_D` misplaced) are damaged/unavailable on disk.
