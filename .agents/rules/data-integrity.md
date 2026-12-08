---
trigger: always_on
description: Dataset preservation, storage-budget protection, archive validation, and GitHub safety rules.
---

# Data Integrity & Storage Protection Rules

1. **Preserve Original Hyperspectral Datasets:** Treat downloaded `.hdr`, `.hyspex`, `.jpg`, `_leaf*.csv`, and `dataverse_files/Data annotation/*.csv` files as immutable raw artifacts (including upstream metadata anomalies like `SWIR_data.csv` `G/D` swaps).
2. **Never Overwrite Source Files:** Never rename, edit, re-encode, or silently patch original dataset files on disk. Derived manifests, QC CSVs, and validation JSONs must go into separate `acquisition_manifests/` or `diagnostics/` outputs.
3. **Validate Archives and Extracted Data:** All reconstructed archives must pass official Dataverse metadata verification, wire-stream `MD5` checksum verification, ZIP64 per-entry `CRC32` + uncompressed-byte checks, path-traversal guards, `audit_wheat_septoria_integrity`, and representative `load_envi_cube` shape/dtype/wavelength checks.
4. **Use Staging Directories and Safe Commits:** Stream and verify archive contents into isolated `_staging_<id>/` temporary folders first, committing atomically into the destination directory only after extraction and integrity validation succeed.
5. **Protect Storage Limits:** Always run filesystem-level free-space checks (`--min-reserve-gb` >= `5.0 GB`, or project-authorized reserve) via `check_storage_budget()` before downloading or extracting large hyperspectral archives; abort immediately if storage margins fail.
6. **Never Download Data Automatically During Normal Application Startup:** Opening the workspace, importing `src/`, running `pytest`, or launching `streamlit run app.py` must remain read-only/local and never initiate network downloads (`doi:10.57745/WVP0FJ` acquisitions happen only via explicit user-approved CLI/script execution).
7. **Keep Large Datasets Out of GitHub:** Never commit `minor project data/`, `Hyperspectral_image/`, `.hyspex`, `.bil`/`.bip`/`.bsq`, `.zip`, `.mat`, `.env`, keys, or multi-megabyte binary artifacts. Verify `.gitignore` and `git status` before staging/pushing.
8. **Preserve Provenance and Manifests:** Keep `data/dataset_manifest.json`, `acquisition_manifests/`, and diagnostic audit reports synchronized when validated acquisitions or storage roots (`WHEAT_SEPTORIA_DATA_DIR`) change, without introducing machine-specific home paths into committed code.
9. **Never Delete Local Data Without Explicit Authorization:** Never run destructive removals against existing `20210311VNIR/`, `20210311SWIR/`, `20210320SWIR/`, `20210324SWIR/`, `20210324VNIR/`, `20210330SWIR/`, `dataverse_files/`, or `diagnostics/` outputs unless explicitly authorized by the developer.
