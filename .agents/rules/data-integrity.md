---
trigger: always_on
description: Raw dataset preservation (Grapevine & Wheat Septoria), checksum gating, staging, and Git exclusion rules.
---

# Data Integrity & Storage Protection Rules

1. **Preserve Original Hyperspectral Datasets:** Treat downloaded Grapevine `datasets/grapevine_poc/` (`.dat`/`.hdr`) and Wheat Septoria `minor project data/` (`.hdr`, `.hyspex`, `.jpg`, `_leaf*.csv`, metadata CSVs) as immutable raw artifacts.
2. **Never Overwrite or Mutate Source Files:** Keep original cubes read-only (`use_memmap=False` isolated loading or verified read-only memmap snapshots). Never rename, clip, re-encode, or modify existing cubes or validated `reports/` / `diagnostics/` artifacts unless explicitly instructed.
3. **Mandatory Official Manifest & MD5 Authentication:** Load verified Grapevine reflectance only via `verify_and_load_grapevine_reflectance_cube()` matching the 8 `GRAPEVINE_POC_SAMPLE_MANIFEST` file IDs (`doi:10.57745/WW7TY7`) and MD5 digests; validate Wheat Septoria archives via official `doi:10.57745/WVP0FJ` MD5/CRC32/ENVI checks.
4. **Safe Staging & Free-Space Protection:** Check available disk space (`>= 5.0 GB` preferred margin via `shutil.disk_usage()`) before downloads; stage partial transfers cleanly before atomic move and never silently overwrite an existing file that fails verification.
5. **No Automatic Network Downloads at Startup:** Opening the workspace, importing `src/`, running `pytest`, or launching `streamlit run app.py` must stay offline/read-only and never initiate dataset downloads.
6. **Keep Raw Data Out of GitHub:** Never commit `datasets/grapevine_poc/`, `minor project data/`, `.dat`/`.hyspex`/`.bil`/`.zip`/`.mat` binaries, `.env`, or secrets. Verify `git check-ignore` and `git ls-files datasets/` cleanly exclude raw cubes.
7. **Never Delete Local Data Uninvited:** Never delete existing `datasets/grapevine_poc/`, `minor project data/`, `reports/`, or `diagnostics/` outputs without explicit developer authorization.
