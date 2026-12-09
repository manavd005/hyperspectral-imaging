# TASK 8A — Application Validation & Test Results

**Project:** HyperCrop Health Intelligence  
**Test Environment:** macOS (`Python 3.13.1`, `Streamlit 1.65.0`, `pytest 9.1.1`)  
**Git Base Preserved:** `10fe479bee605206544a3e7a58132399d7c5ac0c` (zero staging, commits, or pushes)

---

## 1. Automated Test Suite Results

| Check | Command | Result | Scope |
| :--- | :--- | :--- | :--- |
| **Dashboard Unit & UI Smoke Tests** | `MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra tests/test_grapevine_dashboard.py` | **`4 passed` (`9.98s`)** | Manifest enumeration (`8` IDs), missing-directory graceful error (`FileNotFoundError` & UI `AppTest`), synthetic `204`-band pipeline (`RGB`, `CIR`, conservative `{0..4}`, inclusive `{0..6}`, `5` indices excluding `NDWI`), single-pixel + ROI spectral extraction (`> 1.0` preserved), and bounds/NaN errors. |
| **Full Regression Suite** | `MPLCONFIGDIR=/tmp/mpl_cache python3 -m pytest -ra` | **`201 passed, 0 failed, 0 skipped, 10 pre-existing warnings` (`111.53s`)** | Baseline delta: `197` → `201` (`+4` new tests in [`tests/test_grapevine_dashboard.py`](../../tests/test_grapevine_dashboard.py)). All warnings are pre-existing advisory `rasterio`/`tifffile` notices. |

---

## 2. Interactive-Controls `AppTest` & All-8-Sample Verification

Interactive control sweeps and sample switching across all 8 approved Grapevine cubes ran cleanly inside `streamlit.testing.v1.AppTest` (`0` exceptions, `0` error banners):

- **Control Verification (`Fdga1`):**
  - `gv_tolerance_nm`: `20.0 → 12.0 → 20.0` (PASS)
  - `gv_savi_l`: `0.50 → 0.75 → 0.50` (PASS)
  - `gv_stats_scope`: switched cleanly across `Conservative Leaf Total {3,4}` (`NDVI Mean = 0.7557`), `Full Valid Scene` (`NDVI Mean = 0.4168`), and `Inclusive Leaf Total {3,4,5}` (`NDVI Mean = 0.7543`), each updating `5`-row descriptive statistics tables cleanly.
  - `gv_spec_mode` & coordinates: verified `Single Pixel (col, row)` (`(256, 256)` and moved sliders to `(220, 240)`) and switched to `Rectangular Region` (`cols [180, 230), rows [180, 230)`), capturing rendered ROI and single-pixel outputs directly from `app.py`.
- **Missing Dataset Path (`AppTest`):** Setting `gv_dataset_root` to a non-existent `tmp_path` directory rendered an explicit `"does not exist"` error banner cleanly with `0` exceptions.

| Sample ID | Variety | Plot Location | Leaf Condition | Direct Pipeline (`grapevine_dashboard`) | `AppTest` Sample Switch Time | Conservative Leaf Total | Inclusive Leaf Total | Leaf `NDVI` Mean | `AppTest` Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Fdga1`** | Gamay | Couffouleux | `flavescence dorée` | `2.27 s` | `3.70 s` | `26.34%` | `26.44%` | `0.7543` | **PASS** (`3` tables) |
| **`Okga1`** | Gamay | Couffouleux | `healthy` | `2.17 s` | `6.15 s` | `22.87%` | `22.88%` | `0.8242` | **PASS** (`3` tables) |
| **`Noga1`** | Gamay | Couffouleux | `water stress` | `2.21 s` | `7.71 s` | `25.55%` | `26.69%` | `0.6635` | **PASS** (`3` tables) |
| **`Fdfe1`** | Fer | Couffouleux | `flavescence dorée` | `2.26 s` | `5.77 s` | `12.01%` | `12.02%` | `0.8143` | **PASS** (`3` tables) |
| **`Okfe1`** | Fer | Couffouleux | `healthy` | `2.22 s` | `5.94 s` | `12.81%` | `12.82%` | `0.8317` | **PASS** (`3` tables) |
| **`Nofe1`** | Fer | Couffouleux | `water stress` | `2.48 s` | `5.96 s` | `11.59%` | `12.00%` | `0.7508` | **PASS** (`3` tables) |
| **`Fdga11`** | Gamay | Rabastens | `flavescence dorée` | `2.25 s` | `6.16 s` | `12.32%` | `12.44%` | `0.7590` | **PASS** (`3` tables) |
| **`Okga6`** | Gamay | Rabastens | `healthy` | `2.17 s` | `5.82 s` | `13.43%` | `13.52%` | `0.7964` | **PASS** (`3` tables) |

---

## 3. Data Integrity & Preservation Checks

- **Raw Grapevine Cubes:** `16 / 16` `.dat` and `.hdr` files under `datasets/grapevine_poc/` matched official `GRAPEVINE_POC_SAMPLE_MANIFEST` MD5 digests, and `git ls-files datasets/` returned empty.
- **Task 7F Assets Preserved:** `80 / 80` Task `7F` files (CSV, JSON Schema, `31` templates, `31` panels, `8` contact sheets, `8` separated context sheets) matched baseline SHA-256 checksums (`0` mismatches).
- **Previous Code & Docs Preserved:** All `6` restoration context files, `3` Task `7E-R2-R3` files, and existing audit reports under `reports/` remain untouched; no files were staged, committed, or pushed.
