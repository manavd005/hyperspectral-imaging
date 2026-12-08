# Known Limitations & Scientific Blockers

This repository deliberately preserves all unresolved scientific, geometric, calibration, and ground-truth limitations discovered during Tasks 6.1–6.6B-R1. **None of these blockers have been hidden, auto-corrected, or bypassed.**

---

## 1. Summary Decision: Supervised Disease ML Remains **`NO-GO`**

No supervised leaf-level classification, pixel-level lesion segmentation, or HybridSN model training has been authorized or executed. Proceeding directly to disease classification on the current Wheat Septoria dataset risks spurious "accuracy" driven by non-biological confounders.

---

## 2. Critical Blocking Limitations

### A. Coordinate Registration Remains `PARTIALLY_VERIFIED`

- _Data in Brief_ (`10.1016/j.dib.2025.111404`) documents that leaf pixel masks (`_leaf*.csv`) were extracted from MATLAB R2021a reframed images (`1370×781` VNIR; reported `420×306` vs `307` cols on SWIR disk CSVs), **but the MATLAB script and per-image crop start offsets (`dc`) are absent from `doi:10.57745/WVP0FJ`**.
- **VNIR:** Unflipped `cube_col = (col1 - 1) + dc`, empirical `dc ~ 95..120 px`.
- **SWIR:** Horizontally flipped (`cube_col = 320 - col1 + dc`, proven via `.jpg = rot90(band_994nm, k=1)`, `r = 0.99934`), `dc ∈ [-13, 0]`. At coarse `0.75 mm/px` sampling (`217 µm` at working distance per paper), **`67.4%` (`178/264`) of SWIR acquisitions across 4 dates are horizontally `AMBIGUOUS`**, **`25.0%` (`66/264`) fail held-out gradient validation (`QC_FAILED`)**, and only **`4.5%` (`12/264`) pass disjoint landmark validation at `PARTIALLY_VERIFIED`** (`0/36` at `18 dpi`).
- **Policy:** `VerificationStatus` is capped below `VERIFIED` and `labelled_pixel_export_allowed` stays `False`.

### B. Unverified Cross-Date Physical Leaf Tracking (`L1 / L2 / L3`)

- While `190` leaf keys show plausible pot-side (`POT{pot:02d}_{side}`) continuity across dates (`94` `leaf_id`s across `36` `G`-side pot-sides span all 4 SWIR dates), **`0 / 276` leaves have independently verified physical leaf continuity**:
  - Leaves are non-destructively re-mounted on imaging days with median `35.3 px` (up to `100.9 px`) vertical row shifts.
  - **`17` SWIR scans** (plus `2` `20210324VNIR` scans `24_G`, `46_D`) exhibit non-monotonic `(L1, L2, L3)` tray ordering, including rank inversions (`POT21_G` swaps `L1`/`L2` at `18 dpi`) and missing/reappearing leaves (`POT33_G_L2` skipped at `8 dpi`, present at `12/18 dpi`).
  - Destructive sampling at `4, 7, 10, 14, 17 dpi` progressively removes pots (`96 → 72 → 60 → 36`). Missing observations must never be imputed or treated as healthy.

### C. Raw DN ≠ Calibrated Reflectance (`CalibrationStatus: Partially available`)

- Published documentation (`PMC11919375`) confirms raw `.hyspex` cubes contain dark-current-subtracted detector counts (`Number of background = 200`), and each cube contains an in-scene white `Spectralon SRS99` top strip (~rows `0..61`).
- However, **the repository does not supply calibrated reflectance cubes, the `SRS99` calibration certificate $R_{\text{panel}}(\lambda)$, documented panel ROI bounds, or MATLAB calibration code**.
- Acquisition-level QC revealed **`~2.3–2.5%` Raw DN drift** on the stationary bright strip between baseline (`11,042 DN` at `1650 nm`), `8 dpi` (`11,301.5`), and `12 dpi` (`11,320.0`) under identical exposure (`Integration time = 12000`). Cross-date Raw DN differences must **never** be interpreted as disease progression.
- SWIR `.hdr` declares `data ignore value = 16383`, yet cubes contain `0.0%` values at `16383` and `~0.011%` detector flags at `65535` (unexplained upstream convention).

### D. Missing Date-Specific Symptom, Severity & Pixel-Level Disease Labels

- `Data_description.csv` provides **static inoculation assignment** (`Infected` vs `Non-infected`) and a **single static visual `Confidence level`** (`1` or `2`, created because early leaf senescence overlapped symptoms—appearing even on `19` `Non-infected` control leaves).
- **Zero per-date symptom onset dates, severity scores (`%` necrosis/pycnidia), qPCR validation tables, or pixel-level lesion masks exist in `doi:10.57745/WVP0FJ`.**
- Whole-leaf `_leaf*.csv` outlines combine symptomatic and asymptomatic pixels; pixel-level disease classification is strictly unsupported.

### E. Upstream Archive & Metadata Defects

- **Baseline `20210311VNIR`:** `4` missing folders (`18_G, 21_G, 22_G, 23_G`), `6` all-zero binaries (`15_G, 17_G, 19_G, 20_G, 25_G, 26_G`), `5` partial-zero (`09_G..16_G`), `13` null-byte CSVs, `32_G` misplaced inside `31_G/`.
- **Baseline `20210311SWIR`:** `18_D` files misplaced inside `18_G/`; `SWIR_data.csv` swaps `G`/`D` leaf counts on `Pot 13` and `Pot 25` at `-1 dpi` (and `Pot 13/20` at `4/7 dpi`) relative to `VNIR_data.csv` and actual files on disk. Metadata originals are preserved verbatim rather than silently overwritten.
- **Incomplete Temporal Overlap for VNIR:** Only `2021-03-11` (`-1 dpi`) and `2021-03-24` (`12 dpi`) VNIR are included in the reconstructed 6-acquisition profile; `8 dpi` and `18 dpi` exist locally for SWIR only.

---

## 3. Software & Environment Verification Caveats (Non-Scientific)

- **Platform Test Coverage:** On Windows `Python 3.13.1` (`.venv` installed from `requirements-lock.txt`), `139/139` tests passed in the Task 6.8B–6.8C verification. In the earlier historical macOS verification, `134` tests passed; the current `139`-test suite has not been freshly verified on macOS, and Linux remains untested here.
- **Synthetic Sample Scope:** The lightweight fixtures under `sample_data/` verify software ingestion, preprocessing, indexing, masking, feature extraction, and PCA execution only; they do **not** validate biological or Wheat Septoria disease-detection performance.
- **Browser Verification Incomplete:** On Windows `Python 3.13.1` (`.venv`), `app.py` HTTP health checks (`200 ok`) and `sample_data/` workflows (`streamlit.testing.v1.AppTest`) succeeded, whereas live interactive Chrome browser verification could not be completed (`DevToolsActivePort` unavailable).
- **Advisory Library Warnings:** `pytest` emits `10` advisory `rasterio` (`NotGeoreferencedWarning`) and `tifffile` (`DeprecationWarning`) warnings on synthetic GeoTIFF fixtures (not failures), and `app.py` emits `use_container_width` deprecation warnings under `streamlit 1.65.0`.
- **Archived Acquisition Scripts:** Active `check_storage_budget()` in `src/datasets/wheat_septoria_reconstruct.py` uses cross-platform `shutil.disk_usage()`, while historical macOS scripts under `diagnostics/acquisition/` still reference `os.statvfs()`.
