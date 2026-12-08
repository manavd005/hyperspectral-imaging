# Next Steps & Continuation Roadmap

This document defines where development stands after **Task 6.6B-R1** and outlines the safe path forward for the collaborating developer.

---

## 1. Current State & Scientific Verdict

- **Completed Engineering:** Complete cube ingestion, inspection, preprocessing, vegetation indexing, feature engineering, ENVI BIL loader, Wheat Septoria integrity/coordinate QC, multi-date consistency audit, provenance trace, and portable dataset reconstruction (`137/137` unit tests passing).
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
4. **Windows Disk-Space Compatibility Enhancement (Optional Utility):**
   - Update `check_storage_budget()` in `src/datasets/wheat_septoria_reconstruct.py` to fall back from `os.statvfs` to `shutil.disk_usage()` on native Windows (`nt`).
