# AGENTS.md — Persistent Antigravity Project Instructions

## 1. Project Identity & Objective

**HyperCrop Health Intelligence** is a scientifically guarded Python and Streamlit framework for agricultural hyperspectral imaging (`HSI`): standardized `(height, width, bands)` cube ingestion, quality/anomaly diagnostics, non-destructive signal preprocessing, wavelength-aware vegetation indexing, leakage-safe feature engineering, and dataset auditing/reconstruction for Wheat Septoria (`doi:10.57745/WVP0FJ`).

- **Current Completed Milestone:** **Task 6.6B-R1** (plus GitHub handover, pinned lockfile, and reproducible dataset manifest).
- **Overall Supervised Disease ML Status:** **`NO-GO`** on the Wheat Septoria dataset until coordinate registration, physical leaf identity, radiometric calibration, and dated symptom labels are resolved (or a better-documented calibrated dataset is selected).

---

## 2. Main Technologies & Architecture

- **Stack:** Python `>=3.10` (`3.13.1` tested), `numpy`, `scipy`, `pandas`, `rasterio`, `tifffile`, `scikit-image`, `scikit-learn`, `matplotlib`, `Pillow`, `streamlit`, `pytest`.
- **Layered Architecture (`src/`):**
  - `src/data/` — `HyperspectralCube`, GeoTIFF/band-folder loader, zero-copy `np.memmap` ENVI `.hdr`/`.hyspex` BIL/BIP/BSQ loader, validators, wavelength parser.
  - `src/preprocessing/` — Inspection, categorized quality checks, bad-band masking, spectral-only `axis=2` Savitzky-Golay smoothing, numerical scaling (`NormalizationMethod`), `PreprocessingPipeline`.
  - `src/vegetation/` — Dynamic nearest-wavelength selection, safe spectral indices (`NDVI`, `NDRE`, `GNDVI`, `SAVI`, `PRI`, `NDWI`), NDVI canopy masking + morphology + `[row, col]` coordinate extraction.
  - `src/features/` — Per-pixel summary/non-uniform derivative stats, red-edge slope & REIP, `FeatureMatrix`, alignment/collinearity validation, `LeakageFreePCATransformer`.
  - `src/datasets/` — Metadata schemas, group-aware splitting (`SplitStrategy`), Wheat Septoria integrity/disjoint-landmark QC/multi-date audits, Eschikon schema stub, and ZIP64 streaming acquisition (`wheat_septoria_reconstruct.py` + `scripts/reconstruct_dataset.py`).
  - `app.py` — 5-section interactive Streamlit workbench (`sample_data/` fixtures built-in).
  - `diagnostics/` & `data/dataset_manifest.json` — Evidence audits and machine-readable reconstruction manifest.

---

## 3. Mandatory Reading Before Any Significant Work

Read these files in full or relevant scope before proposing changes or writing code:

1. [`docs/ANTIGRAVITY_HANDOFF.md`](docs/ANTIGRAVITY_HANDOFF.md) — Primary technical handover across all modules, tests, audits, and workflows.
2. [`docs/PROJECT_HISTORY.md`](docs/PROJECT_HISTORY.md) — Chronological engineering log (Task 1 through Task 6.6B-R1).
3. [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) — Current readiness matrix (`A–G`) and test/inventory snapshot.
4. [`docs/SCIENTIFIC_METHODOLOGY.md`](docs/SCIENTIFIC_METHODOLOGY.md) — Signal-processing guarantees, disjoint landmark QC, and epistemic guardrails.
5. [`docs/DATASET_RECONSTRUCTION.md`](docs/DATASET_RECONSTRUCTION.md) — Official source (`doi:10.57745/WVP0FJ`), storage footprints, and CLI reconstruction workflow.
6. [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) — Authorized immediate priorities and prohibited premature ML work.

Additional references: [`README.md`](README.md), [`docs/PROJECT_ARCHITECTURE.md`](docs/PROJECT_ARCHITECTURE.md), [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md), [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md), [`docs/DEVELOPMENT_GUIDE.md`](docs/DEVELOPMENT_GUIDE.md), [`docs/SETUP.md`](docs/SETUP.md), [`docs/ANTIGRAVITY_FIRST_SESSION.md`](docs/ANTIGRAVITY_FIRST_SESSION.md).

---

## 4. Documented Dataset Inventory

Large `.hyspex` binaries (`~110.97 GB` uncompressed across 6 local acquisitions) are excluded from Git and live under `$WHEAT_SEPTORIA_DATA_DIR` (default `minor project data/`). Use `python scripts/reconstruct_dataset.py --list` or `sample_data/` synthetic GeoTIFFs on fresh laptops:

- `20210311VNIR` (`-1 dpi`, `55.58 GB`, `82/96` clean baseline) & `20210311SWIR` (`-1 dpi`, `6.81 GB`, `93/96` clean baseline)
- `20210320SWIR` (`8 dpi`, `5.11 GB`, `72/72` clean) & `20210324SWIR` (`12 dpi`, `4.26 GB`, `60/60` clean)
- `20210324VNIR` (`12 dpi`, `36.66 GB`, `60/60` clean — acquired via ZIP64 streaming in Task 6.6B-R1)
- `20210330SWIR` (`18 dpi`, `2.55 GB`, `36/36` clean)
- Metadata CSVs (`dataverse_files/Data annotation/`): `Data_description.csv`, `VNIR_data.csv`, `SWIR_data.csv`.

---

## 5. Scientific Limitations & Mandatory Safeguards

1. **Genuine Hyperspectral Data Only:** Reject `.jpg`/`.png` RGB previews (`validate_file_path` / `load_envi_cube`); never treat visual previews as spectral cubes.
2. **Raw DN != Reflectance:** `.hyspex` cubes store dark-subtracted detector counts (`uint16`), not calibrated physical reflectance; never invent calibration coefficients or relabel normalized cubes as reflectance.
3. **Coordinate Provenance Is `PARTIALLY_VERIFIED`:** Missing MATLAB crop offsets keep `labelled_pixel_export_allowed = False`. Never promote registration status to `VERIFIED` or bypass disjoint landmark QC gates.
4. **Physical Leaf Identity & Symptom Labels Unverified:** `0/276` leaves have verified physical `L1/L2/L3` cross-date tracking; zero per-date symptom severity scores or pixel lesion masks exist; static treatment (`Infected`/`Non-infected`) is not a pixel lesion label; vegetation indices alone do not diagnose disease.
5. **No Premature Supervised Disease ML & No Leakage:** Do **not** train leaf/pixel disease classifiers or HybridSN on Wheat Septoria until blockers are resolved. Always split datasets by `pot_id`/`plant_id`/`source_image_id` and fit PCA strictly on training partitions.

---

## 6. Data-Integrity & Development Workflow Rules

- **Inspect Existing Code First:** Always inspect relevant `src/`, `tests/`, and `app.py` implementations before designing or editing code; preserve completed working modules unless fixing a verified bug.
- **Data Integrity:** Never modify, overwrite, or delete original downloaded datasets or metadata CSVs (`SWIR_data.csv` upstream swaps are audited, not edited). Never auto-download large archives during app startup; keep staging cleanup, checksum/storage gates (`--min-reserve-gb`), and `.gitignore` exclusions intact.
- **Scoped Verification Loop:** Work sequentially in scoped tasks. Add/update self-contained unit tests (no 111 GB dependency in `pytest`), review diffs and test outputs, verify each task passes completely before moving to the next, and never report unverified success.
