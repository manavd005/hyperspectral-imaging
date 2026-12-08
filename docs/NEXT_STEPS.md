# Next Steps & Continuation Roadmap

This document defines where development stands after **Task 6.6B-R1** and outlines the safe path forward for the collaborating developer.

---

## 1. Current State & Scientific Verdict

- **Completed Engineering:** Complete cube ingestion, inspection, preprocessing, vegetation indexing, feature engineering, ENVI BIL loader, Wheat Septoria integrity/coordinate QC, multi-date consistency audit, provenance trace, and portable dataset reconstruction (`139/139` unit tests passing on Windows `Python 3.13.1` `.venv` installed from `requirements-lock.txt` in Task 6.8B–6.8C, with `10` advisory `rasterio`/`tifffile` warnings; `134` tests passed in the earlier historical macOS verification, and the current `139`-test suite has not been freshly verified on macOS).
- **Streamlit Workbench Status:** Live HTTP startup and `sample_data/` workflows verified via `AppTest` (software execution only, not biological/disease validity; `streamlit 1.65.0` emits advisory `use_container_width` warnings); interactive Chrome browser verification remains incomplete (`DevToolsActivePort` unavailable).
- **Local Reconstructible Profile:** `6` validated Wheat Septoria acquisitions (`-1 dpi` VNIR+SWIR, `8 dpi` SWIR, `12 dpi` VNIR+SWIR, `18 dpi` SWIR).
- **Current Supervised ML Status:** **`NO-GO`** on Wheat Septoria until critical gaps are closed or an alternative, better-documented dataset is selected.

---

## 2. Work That MUST NOT Be Attempted Yet

Do **not** skip ahead to model benchmarking before closing blocking gaps:

- **Do NOT train HybridSN, 3D-CNN, or pixel-level lesion classifiers** on current Wheat Septoria leaf CSVs (crop offsets are `PARTIALLY_VERIFIED`, pixel export is disabled, and zero pixel lesion masks exist).
- **Do NOT convert Raw DN cubes to reflectance using invented coefficients** or assumed scalar constants.
- **Do NOT claim multi-date disease progression** directly from uncalibrated `Raw DN` curves (stationary white reference targets shift by `~2.5%` across dates).
- **Do NOT group cross-validation splits by raw image patch or `L1/L2/L3`** without verifying physical leaf identity (`pot_id` / `plant_id` grouping is mandatory).

---

## 3. Immediate Safe Next Development Tasks

1. **Multimodal Baseline Inspection (`12 dpi` + `-1 dpi` VNIR vs SWIR):**
   - Now that both `20210311VNIR` and `20210324VNIR` (`60/60` clean groups!) sit alongside `20210311SWIR` and `20210324SWIR`, run a non-training **VNIR multi-date consistency & `PARTIALLY_VERIFIED` coordinate QC audit** mirroring Task 6.4 (`1370×1024`, `0.28 mm/px` VNIR will clarify whether `12 dpi` VNIR geometry is significantly sharper than SWIR).
   - Quantify `SRS99` top bright-strip DN drift in `20210324VNIR` vs `20210311VNIR`.
2. **Author Clarification Follow-Up (User/PI Action):**
   - Review [diagnostics/provenance/author_questions.md](../diagnostics/provenance/author_questions.md) covering MATLAB cropping anchors (`dc`, `306` vs `307`), leaf tagging (`L1/L2/L3`), `SRS99` calibration curve $R_{\text{panel}}(\lambda)$ / panel ROI, dated symptom severity scores, and the `-1/4/7 dpi` `G/D` table swaps.
3. **Evaluate Alternative Agricultural Hyperspectral Datasets (High Priority):**
   - Notice **the crop or disease domain may change** if an openly available, fully calibrated, better-documented agricultural hyperspectral dataset is identified (providing calibrated reflectance cubes, documented ground-truth symptom/severity labels, and unambiguous ROI masks or pixel masks).
   - Re-use `src/datasets/base.py`, `src/datasets/label_schema.py`, `src/datasets/dataset_validation.py`, and `src/datasets/splitting.py` to audit candidate datasets before investing in deep-learning pipelines.
4. **Windows Disk-Space Compatibility (`Completed in Task 6.8B`):**
   - `check_storage_budget()` in `src/datasets/wheat_septoria_reconstruct.py` now uses cross-platform `shutil.disk_usage()` instead of `os.statvfs()` and passes `139/139` tests on Windows `Python 3.13.1`.
5. **Interactive Browser Smoke Check (Optional UI Follow-Up):**
   - Complete interactive Chrome DOM/UI verification of `app.py` once Chrome remote debugging is available, and optionally migrate `use_container_width` calls to `width=...` for `streamlit>=1.65.0`.
